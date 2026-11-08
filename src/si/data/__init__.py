"""Trace schema, parser and QA checks for the datasets.

`schema.py` is owned by the lead and changes only by PR: every dataset uses it. `loader.py` and
`qa.py` are owned by the Bridge (the member who sits in both pods), because both studies write
into the same schema and all later modelling reads it back through here. One owner is what stops
the two studies' datasets drifting apart.

Due: QA checks in use for the Week 4 dry runs.
"""
