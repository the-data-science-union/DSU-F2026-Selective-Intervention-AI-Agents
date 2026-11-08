"""Trace schema, parser and QA checks for the datasets.

`schema.py` is owned by the lead and changes only by PR: every dataset uses it. `loader.py` and
`qa.py` are owned by **one named member of Pod A**, as a second hat, because both studies write
into the same schema and all later modelling reads it back through here. One owner is what stops
the two studies' datasets drifting apart — and putting that person in Pod A means every schema
change gets a reader from outside Pod B.

Due: QA checks in use for the Week 4 dry runs.
"""
