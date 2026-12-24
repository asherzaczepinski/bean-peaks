# Learned Radius

Asher's project (started Dec 23 2026): clustering where every point carries its own circle.

- **Adaptive DBSCAN**: in crowded places the circles are small, in sparse places they grow, so a group can keep
  going through a thin stretch. Two points join only if each is inside the other's circle.
- **Learned radius**: a transformer looks at all the points and decides each circle's size, trained on labelled
  data to make circles big enough to reach their own group but not the next one.
- **Overlap peaks**: where many circles overlap is a peak; groups grow out from the peaks.

`PLAN.md` has the methods and the pass/fail rules (written before any run). `radius.py` has the code; it reads the
datasets and the SHAPES transformer from `~/Desktop/Learning to Cluster` and runs only on a rented Vast box
(`cloud/run_on_vast.sh`, dry run by default). `report.py` turns the results into `RESULTS.md` on the Mac.

## Dropped: aura (Dec 23 2026)
Asher tried "aura" in the Cluster Lab playground (imaginary points on the lines between mutual near neighbours,
sticky connected fields, ring detection) and dropped it: **do not use aura as a method** in this project.
