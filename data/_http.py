"""Shared HTTP settings for the data loaders.

Generic contact on purpose: SEC (and FRED) ask automated clients for a
User-Agent; this one identifies the script without any personal details.
"""
USER_AGENT = "stock-research-script admin@example.org"
