import streamlit as st
import pandas as pd
import numpy as np
import json
import time
from typing import List, Dict, Tuple
import math
import os

# ---- OpenAI client (v1) ----
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

TITLE = "Team Builder – Objective-Aware Grouping from CVs"
DESCRIPTION = (
    "Upload an Excel/CSV with columns **Name**, **Email**, **CV**. "
    "Specify the course objective and group size. "
    "Provide your OpenAI API key to extract structured profiles, "
    "compute compatibility, and build teams. "
    "Download the result as a CSV suitable for mail merge."
)

# Default model names (can override with environment variables)
DEFAULT_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_TEXT_MODEL = os.environ.get("TEXT_MODEL", "gpt-4o-mini")

st.set_page_config(page_title=TITLE, layout="wide")
st.title(TITLE)
st.markdown(DESCRIPTION)

with st.sidebar:
    st.subheader("Settings")
    api_key = st.text_input("OpenAI API key", type="password", help="Your key is only used during this session.")
    objective = st.text_area(
        "Course objective",
        value="Form balanced teams that can collaborate effectively on the course objective.",
        height=120
    )
    strategy = st.selectbox(
        "Compatibility strategy",
        options=[
            "Balanced: similarity + complementary skills",
            "Similarity only (cluster similar profiles)",
            "Complementarity only (maximize diverse skills)"
        ],
        index=0,
        help="How pairwise compatibility is scored."
    )
    min_size = st.number_input("Min team size", value=3, min_value=2, max_value=10, step=1)
    max_size = st.number_input("Max team size", value=4, min_value=2, max_value=10, step=1)
    random_seed = st.number_input("Random seed (optional)", value=0, step=1)
    build_btn = st.button("Build Teams", type="primary")

uploaded = st.file_uploader("Upload file (.xlsx, .xls, or .csv) with columns: Name, Email, CV", type=["xlsx", "xls", "csv"])

def _need_cols(df: pd.DataFrame, cols: List[str]) -> Tuple[bool, List[str]]:
    missing = [c for c in cols if c not in df.columns]
    return (len(missing) == 0, missing)

def _safe_trim(text: str, max_chars: int = 8000) -> str:
    if text is None:
        return ""
    s = str(text)
    if len(s) <= max_chars:
        return s
    head = s[: int(max_chars * 0.7)]
    tail = s[-int(max_chars * 0.3):]
    return head + "\n...\n" + tail

def _client_or_error(key: str):
    if OpenAI is None:
        st.error("OpenAI SDK not installed. Add `openai` to your environment.")
        return None
    if not key:
        st.error("Please provide an OpenAI API key.")
        return None
    try:
        client = OpenAI(api_key=key)
        return client
    except Exception as e:
        st.error(f"Failed to init OpenAI client: {e}")
        return None

def embed_texts(client, texts: List[str], model: str) -> np.ndarray:
    vecs = []
    B = 32
    for i in range(0, len(texts), B):
        batch = texts[i:i+B]
        resp = client.embeddings.create(model=model, input=batch)
        vecs.extend([d.embedding for d in resp.data])
    return np.array(vecs, dtype=np.float32)

def cosine_sim_matrix(X: np.ndarray) -> np.ndarray:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return np.clip(np.matmul(Xn, Xn.T), -1.0, 1.0)

def jaccard_diversity_matrix(tag_lists: List[List[str]]) -> np.ndarray:
    n = len(tag_lists)
    J = np.zeros((n, n), dtype=np.float32)
    sets = [set([t.strip().lower() for t in tags if str(t).strip()]) for tags in tag_lists]
    for i in range(n):
        for j in range(i, n):
            a, b = sets[i], sets[j]
            if not a and not b:
                d = 0.0
            else:
                inter = len(a & b)
                union = len(a | b) if (a | b) else 1
                d = 1.0 - (inter / union)
            J[i, j] = J[j, i] = d
    np.fill_diagonal(J, 0.0)
    return J

def extract_structured_profiles(client, df: pd.DataFrame, text_model: str, objective: str) -> Tuple[List[Dict], List[str]]:
    profiles = []
    raws = []
    progress = st.progress(0.0, text="Extracting profiles...")
    total = len(df)
    for i, row in enumerate(df.itertuples(index=False), 1):
        name = getattr(row, "Name")
        cv = _safe_trim(getattr(row, "CV"))
        prompt = (
            "You are helping form student teams for a course. "
            "Given a single student's CV/resume text and the course objective, "
            "extract a compact JSON profile.\n\n"
            f"Course objective: {objective}\n\n"
            "CV text:\n\"\"\"\n" + cv + "\n\"\"\"\n\n"
            "Return ONLY JSON with fields:\n"
            "{\n"
            '  "summary": "<max 80 words>",\n'
            '  "top_skills": ["<skill1>", "..."],\n'
            '  "interests": ["<interest1>", "..."],\n'
            '  "skill_tags": ["<lowercase tags, max 15, short phrases>"]\n'
            "}\n"
        )
        try:
            resp = client.chat.completions.create(
                model=text_model,
                messages=[
                    {"role": "system", "content": "Return strictly valid JSON. No extra commentary."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            content = resp.choices[0].message.content.strip()
            raws.append(content)
            obj = json.loads(content)
            profiles.append({
                "name": name,
                "summary": str(obj.get("summary", ""))[:800],
                "top_skills": [str(x) for x in obj.get("top_skills", [])][:15],
                "interests": [str(x) for x in obj.get("interests", [])][:10],
                "skill_tags": [str(x).lower() for x in obj.get("skill_tags", [])][:15]
            })
        except Exception as e:
            st.warning(f"Profile extraction failed for {name}: {e}")
            profiles.append({
                "name": name,
                "summary": "",
                "top_skills": [],
                "interests": [],
                "skill_tags": []
            })
            raws.append("{}")
        progress.progress(i/total, text=f"Extracted {i}/{total}")
    return profiles, raws

def build_match_lists(names: List[str], simM: np.ndarray, divM: np.ndarray, strategy: str, K: int = 5) -> List[List[int]]:
    weights = {
        "Similarity only (cluster similar profiles)": (1.0, 0.0),
        "Complementarity only (maximize diverse skills)": (0.0, 1.0),
        "Balanced: similarity + complementary skills": (0.5, 0.5),
    }
    ws = weights.get(strategy, (0.5, 0.5))
    S = ws[0] * simM + ws[1] * divM
    np.fill_diagonal(S, -np.inf)
    ranked = []
    for i in range(len(names)):
        order = np.argsort(-S[i])
        ranked.append([int(j) for j in order[:K]])
    return ranked

def greedy_make_teams(
    names: List[str],
    ranked_matches: List[List[int]],
    min_size: int,
    max_size: int,
    simM: np.ndarray,
) -> List[List[int]]:
    """
    Assign each person to exactly one team while respecting min/max team sizes.
    Heuristic:
    - Choose a feasible number of teams based on bounds
    - Compute target sizes per team that sum to N and lie within [min_size, max_size]
    - Order students by "difficulty" (lower average similarity first)
    - Greedily place each student into the team (with remaining capacity) that maximizes
      the sum of similarities to current members
    """
    num_people = len(names)
    if num_people == 0:
        return []

    # 1) Determine feasible number of teams
    teams_min = int(np.ceil(num_people / max(1, max_size)))
    teams_max = int(np.floor(num_people / max(1, min_size))) if min_size > 0 else num_people
    if teams_min < 1:
        teams_min = 1
    if teams_max < teams_min:
        teams_max = teams_min

    def compute_targets(num_teams: int) -> List[int]:
        base = num_people // num_teams
        extra = num_people % num_teams
        targets = [base + (1 if i < extra else 0) for i in range(num_teams)]
        return targets

    chosen_T = None
    target_sizes: List[int] = []
    for T in range(teams_min, teams_max + 1):
        ts = compute_targets(T)
        if all(min_size <= s <= max_size for s in ts):
            chosen_T = T
            target_sizes = ts
            break
    if chosen_T is None:
        # Fallback to teams_min; clip to bounds as best-effort
        chosen_T = teams_min
        target_sizes = [int(np.clip(s, min_size, max_size)) for s in compute_targets(chosen_T)]
        # Adjust to sum to N if clipping changed totals
        delta = num_people - sum(target_sizes)
        i = 0
        while delta != 0 and 0 <= i < len(target_sizes):
            if delta > 0 and target_sizes[i] < max_size:
                target_sizes[i] += 1
                delta -= 1
            elif delta < 0 and target_sizes[i] > min_size:
                target_sizes[i] -= 1
                delta += 1
            i = (i + 1) % len(target_sizes)

    # 2) Order students by difficulty (lower average similarity first)
    with np.errstate(invalid="ignore"):
        row_sums = np.sum(simM, axis=1) - np.diag(simM)
        denom = max(1, num_people - 1)
        avg_sim = row_sums / denom
    order = list(np.argsort(avg_sim))  # ascending: hard-to-place first

    # 3) Greedy placement maximizing within-team similarity under capacity
    teams: List[List[int]] = [[] for _ in range(chosen_T)]

    def team_gain(team_indices: List[int], cand: int) -> float:
        if not team_indices:
            return 0.0
        return float(np.nansum([simM[cand, m] for m in team_indices]))

    for person in order:
        # candidate teams with capacity
        candidates = [k for k in range(chosen_T) if len(teams[k]) < target_sizes[k]]
        if not candidates:
            # should not happen, but place into the smallest team
            k_best = int(np.argmin([len(t) for t in teams]))
            teams[k_best].append(person)
            continue
        # choose team maximizing gain; tie-breaker: smaller team first
        k_best = max(
            candidates,
            key=lambda k: (team_gain(teams[k], person), -len(teams[k]))
        )
        teams[k_best].append(person)

    # 4) Final sanity: ensure all sizes match targets by moving from overfull to underfull
    # (this is rare given greedy respects capacity; included for robustness)
    overfull = [k for k in range(chosen_T) if len(teams[k]) > target_sizes[k]]
    underfull = [k for k in range(chosen_T) if len(teams[k]) < target_sizes[k]]
    for k in list(overfull):
        while len(teams[k]) > target_sizes[k] and underfull:
            # pick an underfull team u that gives best gain for any member moved
            u = underfull[0]
            # move the member with smallest loss from k to u
            member = min(
                teams[k],
                key=lambda m: (team_gain(teams[k], m))
            )
            teams[k].remove(member)
            teams[u].append(member)
            if len(teams[u]) >= target_sizes[u]:
                underfull.pop(0)

    # Ensure each index appears exactly once
    seen = set()
    for t in teams:
        for x in list(t):
            if x in seen:
                t.remove(x)
            else:
                seen.add(x)
    missing = [i for i in range(num_people) if i not in seen]
    for i in missing:
        k_best = int(np.argmin([len(t) for t in teams]))
        teams[k_best].append(i)

    return teams

def explain_team(client, text_model: str, objective: str, team_rows: pd.DataFrame, member_profiles: Dict[str, Dict]) -> Dict:
    members = []
    for _, r in team_rows.iterrows():
        name = r["Name"]
        prof = member_profiles.get(name, {})
        members.append({
            "name": name,
            "email": r["Email"],
            "summary": prof.get("summary", ""),
            "top_skills": prof.get("top_skills", []),
            "interests": prof.get("interests", []),
            "skill_tags": prof.get("skill_tags", []),
        })
    prompt = (
        "You will receive a list of team members with short profiles. "
        "Given the stated course objective, write a concise explanation of why this group is a good fit, "
        "and propose exactly three concrete project directions.\n\n"
        f"Course objective: {objective}\n\n"
        f"Team profiles (JSON):\n{json.dumps(members, ensure_ascii=False)}\n\n"
        "Return **ONLY** valid JSON with fields:\n"
        "{\n"
        '  "group_explanation": "<120-200 words>",\n'
        '  "suggested_directions": ["<direction 1>", "<direction 2>", "<direction 3>"]\n'
        "}\n"
    )
    try:
        resp = client.chat.completions.create(
            model=text_model,
            messages=[
                {"role": "system", "content": "Return strictly valid JSON. No extra commentary."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        content = resp.choices[0].message.content.strip()
        obj = json.loads(content)
        return {
            "group_explanation": str(obj.get("group_explanation", ""))[:1200],
            "suggested_directions": [str(x) for x in obj.get("suggested_directions", [])][:3]
        }
    except Exception as e:
        return {"group_explanation": f"(automatic explanation failed: {e})", "suggested_directions": ["", "", ""]}

# -------- RUN --------
if build_btn:
    if uploaded is None:
        st.error("Please upload a file first.")
    elif min_size > max_size:
        st.error("Min team size cannot exceed max team size.")
    else:
        if uploaded.name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        else:
            df = pd.read_excel(uploaded)

        ok, missing = _need_cols(df, ["Name", "Email", "CV"])
        if not ok:
            st.error(f"Missing required columns: {missing}")
        else:
            client = _client_or_error(api_key)
            if client is None:
                st.stop()

            profiles, _ = extract_structured_profiles(client, df, DEFAULT_TEXT_MODEL, objective)
            member_profiles = {p["name"]: p for p in profiles}

            texts = [
                p["summary"] + "\nskills: " + ", ".join(p["top_skills"]) +
                "\ninterests: " + ", ".join(p["interests"]) +
                "\ntags: " + ", ".join(p["skill_tags"])
                for p in profiles
            ]

            with st.spinner("Computing embeddings and compatibility..."):
                X = embed_texts(client, texts, DEFAULT_EMBEDDING_MODEL)
                simM = cosine_sim_matrix(X)
                divM = jaccard_diversity_matrix([p["skill_tags"] for p in profiles])
                ranked = build_match_lists(list(df["Name"].astype(str)), simM, divM, strategy, K=5)
                if random_seed:
                    np.random.seed(int(random_seed))
                teams_idx = greedy_make_teams(list(df["Name"]), ranked, int(min_size), int(max_size), simM)

            out_rows = []
            for t_i, members in enumerate(teams_idx, start=1):
                team_df = df.iloc[members][["Name", "Email"]]
                explanation = explain_team(client, DEFAULT_TEXT_MODEL, objective, team_df, member_profiles)
                member_names = [df.iloc[idx]["Name"] for idx in members]
                for idx in members:
                    out_rows.append({
                        "Team": f"Team {t_i}",
                        "Name": df.iloc[idx]["Name"],
                        "Email": df.iloc[idx]["Email"],
                        "Team Members (names)": "; ".join(member_names),
                        "Group Explanation": explanation["group_explanation"],
                        "Suggested Direction 1": explanation["suggested_directions"][0],
                        "Suggested Direction 2": explanation["suggested_directions"][1],
                        "Suggested Direction 3": explanation["suggested_directions"][2],
                    })

            result_df = pd.DataFrame(out_rows)
            st.success("Done.")
            st.dataframe(result_df, use_container_width=True)
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download CSV for Mail Merge",
                data=csv_bytes,
                file_name="team_assignments_mailmerge.csv",
                mime="text/csv"
            )

st.markdown("---")
st.caption("This app generalizes startup-style matching to any course objective, using compatibility scoring between profiles.")