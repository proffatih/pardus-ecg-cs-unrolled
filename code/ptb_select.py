"""
ptb_select.py — patient-level random selection of the PTB cross-database test set.

The SPL version used the first 40 records of the PhysioNet list, which belong to
only 15 patients.  Here one record per patient (the first in the PhysioNet
listing) is taken for a random sample of 40 patients drawn with a fixed seed
from all patients in the database, so the cross-database test set is
patient-disjoint and not ordered by enrolment.

Output: data/ptbdb_jbhi/<patient>/<record>.{hea,dat}, results/ptb_selection.csv
"""
import os, csv
import numpy as np
import wfdb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "data", "ptbdb_jbhi")
N_PATIENTS, SEED = 40, 0


def main():
    recs = wfdb.get_record_list("ptbdb")
    first = {}
    for r in recs:
        p = r.split("/")[0]
        first.setdefault(p, r)
    patients = sorted(first)
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(patients), N_PATIENTS, replace=False))
    chosen = [first[patients[i]] for i in pick]
    os.makedirs(OUT, exist_ok=True)
    for r in chosen:
        p, rec = r.split("/")
        d = os.path.join(OUT, p)
        if not os.path.exists(os.path.join(d, rec + ".hea")):
            wfdb.dl_database("ptbdb", d, records=[r.split("/")[1]] if False else [r],
                             annotators=None)
    with open(os.path.join(ROOT, "results", "ptb_selection.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["patient", "record", "n_patients_in_db", "seed"])
        for r in chosen:
            w.writerow([r.split("/")[0], r, len(patients), SEED])
    print(f"{len(patients)} patients in PTB; selected {len(chosen)}")


if __name__ == "__main__":
    main()
