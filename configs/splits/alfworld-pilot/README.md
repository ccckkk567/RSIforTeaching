# ALFWorld pilot splits
Use the official ALFWorld 0.4.2 download. The release script installs JSON 2.1.1 and the 2.1.2 TextWorld games under json_2.1.1. Run scripts/setup/prepare_alfworld_pilot.py once for both models. The released archives yielded 3,553 eligible train games and 140 eligible valid_seen games. Each relative path identifies one game. Retain these files on resume.

Use train and valid_seen only. Exclude movable/Sliced paths, unknown types, missing metadata or games and games without a true solvable flag. Sort each eligible pool by relative path. In official type-ID order 1–6, draw 11/11/11/11/10/10 train and 6/6/5/5/5/5 dev games. Use one Python Random(42) for train followed by dev. Shuffle each combined split after its draws.
