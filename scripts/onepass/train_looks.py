"""Train S5: the S4 recipe with a season-wide identity, so one robot at two events is a positive.

    python -m scripts.onepass.train_looks train --name s5_a --steps 6000 ...   (embedder.py options)
"""

from scripts.teacher.students import embedder

embedder.ident = lambda r: (r["event"][:4], r["team"])

if __name__ == "__main__":
    embedder.main()
