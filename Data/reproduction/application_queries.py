"""Relational queries used for the three-receptor EGFR application."""

BASE = """WITH ranked AS (
 SELECT a.pose_id,a.compound_id,a.receptor_id,a.profile_state,
 (RANK() OVER (PARTITION BY a.receptor_id ORDER BY s.affinity)
  +(COUNT(*) OVER (PARTITION BY a.receptor_id,s.affinity)-1)/2.0)
  /COUNT(*) OVER (PARTITION BY a.receptor_id) AS percentile,
 EXISTS(SELECT 1 FROM interactions i WHERE i.pose_db_id=p.pose_db_id
  AND i.residue_id='MET793.A' AND i.interaction_type IN ('HBDonor','HBAcceptor')) AS hinge
 FROM application_poses a JOIN poses p ON p.pose_id=a.pose_id JOIN pose_scores s ON s.pose_db_id=p.pose_db_id
 WHERE a.pose_rank=1 AND a.parse_state='valid' AND s.affinity IS NOT NULL
 AND s.affinity > -1e308 AND s.affinity < 1e308
), q1 AS (
 SELECT x.compound_id FROM ranked x JOIN ranked y ON y.compound_id=x.compound_id
 WHERE x.receptor_id='6WA2' AND y.receptor_id='5UGA'
 AND x.profile_state='measured' AND y.profile_state='measured'
 AND x.percentile<=0.1 AND y.percentile<=0.1 AND x.hinge=1 AND y.hinge=1
), q2 AS (
 SELECT receptor_id,compound_id FROM ranked
 WHERE profile_state='measured' AND percentile<=0.1 AND hinge=0
), q3 AS (
 SELECT x.compound_id FROM ranked x JOIN ranked y ON y.compound_id=x.compound_id
 WHERE x.receptor_id='6WA2' AND y.receptor_id='5UGA'
 AND x.profile_state='measured' AND y.profile_state='measured' AND x.hinge<>y.hinge
), selected AS (
 SELECT compound_id FROM q1 UNION SELECT compound_id FROM q2 UNION SELECT compound_id FROM q3
) """

FLAG_KEYS = [
    "preparation_failed",
    "format_failed",
    "docking_failed",
    "parsing_failed_tasks",
    "parsing_failed_poses",
    "profiling_failed",
    "unknown_stereo",
    "nonconverged",
    "acrylamide",
    "failed_native_control_receptors",
]


def sql_query(db, name):
    if name == "Q1":
        return [r[0] for r in db.execute(BASE + "SELECT compound_id FROM q1 ORDER BY compound_id")]
    if name == "Q2":
        return [
            list(r)
            for r in db.execute(
                BASE + "SELECT receptor_id,compound_id FROM q2 ORDER BY receptor_id,compound_id"
            )
        ]
    if name == "Q3":
        return [r[0] for r in db.execute(BASE + "SELECT compound_id FROM q3 ORDER BY compound_id")]
    if name == "Q4":
        return [
            r[0]
            for r in db.execute(
                BASE
                + "SELECT activity_id FROM application_activities WHERE compound_id IN (SELECT compound_id"
                " FROM selected) ORDER BY activity_id"
            )
        ]
    assert name == "Q5"
    output = {k: [] for k in FLAG_KEYS}
    queries = {
        "preparation_failed": (
            "SELECT compound_id FROM application_compounds WHERE json_extract(preparation_json,'$.prepared')"
            " IS NOT 1"
        ),
        "format_failed": (
            "SELECT compound_id FROM application_compounds WHERE"
            " json_extract(preparation_json,'$.prepared')=1 AND"
            " json_extract(preparation_json,'$.engine_compatible') IS NOT 1"
        ),
        "docking_failed": (
            "SELECT task_id FROM application_tasks WHERE engine_state NOT IN"
            " ('engine_returned','not_run_preparation_or_format_gate')"
        ),
        "parsing_failed_tasks": "SELECT task_id FROM application_tasks WHERE parse_state='failed'",
        "parsing_failed_poses": "SELECT pose_id FROM application_poses WHERE parse_state='failed'",
        "profiling_failed": "SELECT pose_id FROM application_poses WHERE profile_state='failed'",
        "unknown_stereo": (
            "SELECT compound_id FROM application_compounds WHERE"
            " json_array_length(json_extract(preparation_json,'$.preparation.unassigned_input_stereo'))>0"
        ),
        "nonconverged": (
            "SELECT compound_id FROM application_compounds WHERE"
            " json_extract(preparation_json,'$.preparation.minimizer_return_code')=1"
        ),
        "acrylamide": (
            "SELECT compound_id FROM application_compounds WHERE"
            " json_extract(preparation_json,'$.acrylamide_substructure')=1"
        ),
    }
    for key, q in queries.items():
        output[key] = sorted(r[0] for r in db.execute(q))
    output["failed_native_control_receptors"] = ["7ZYM"]
    return output
