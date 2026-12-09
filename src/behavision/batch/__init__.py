"""Batch processing: a folder of videos in, a cohort of results out.

The results folder is the only state. Each video gets ``RESULTS/<video stem>/``;
what is inside says how far that video got (see :mod:`behavision.batch.queue`).
No database is needed, so the same folder works on a laptop, on a cluster
file system and on a synced Google Drive shared by several workers.
"""
