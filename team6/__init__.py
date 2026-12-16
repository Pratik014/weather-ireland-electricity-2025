"""Team 6: how weather drives Ireland's electricity system in 2025.

Pipeline modules, in the order run_pipeline.py uses them:
    storage        database connections (PostgreSQL + MongoDB) and save helpers
    ingestion      raw data -> databases, stored unchanged
    preprocessing  cleaning of each dataset + the hourly / daily join
    analysis       statistics, tests and the wind models
    visualisation  seaborn (PNG) and plotly (HTML) charts
    run_pipeline   runs every step:  python -m team6.run_pipeline

Team: Pratik (Open-Meteo weather), Simon (EirGrid, join, wind model),
Dhanashri (Met Éireann, electricity demand).
"""
