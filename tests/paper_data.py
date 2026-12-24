"""Counts published in arXiv:2612.33656, used as reference values."""

# benchmark: (pairs, (orig0/judge0, orig0/judge1, orig1/judge0, orig1/judge1), share in %)
TABLE1_GPT = {
    "CoSQA": (1954, (1536, 374, 14, 30), 92.6),
    "CoSQA+": (2000, (1603, 343, 8, 46), 88.2),
    "CSN-Adv": (1989, (1651, 306, 1, 31), 90.8),
    "CSN-Orig": (1999, (1859, 108, 2, 30), 78.3),
    "CSN-Query": (1977, (1677, 152, 42, 106), 58.9),
    "RepoQA": (1942, (1644, 260, 0, 38), 87.2),
    "All": (11861, (9970, 1543, 67, 281), 84.6),
}
TABLE7_QWEN = {
    "CoSQA": (1954, (1488, 422, 15, 29), 93.6),
    "CoSQA+": (2000, (1597, 349, 3, 51), 87.2),
    "CSN-Adv": (1989, (1412, 545, 4, 28), 95.1),
    "CSN-Orig": (1999, (1730, 237, 1, 31), 88.4),
    "CSN-Query": (1977, (1663, 166, 43, 105), 61.3),
    "RepoQA": (1942, (1472, 432, 3, 35), 92.5),
    "All": (11861, (9362, 2151, 69, 279), 88.5),
}

# (original, GPT-5.4, Qwen3-32B) label combinations over all 11,861 pairs. They follow from the
# "All" rows of Tables 1 and 7 and the 1,291 (Table 3) and 1,556 (Section 2) consensus counts.
JOINT_COUNTS = {
    (0, 1, 1): 1291,
    (0, 1, 0): 1543 - 1291,
    (1, 1, 1): 1556 - 1291,
    (1, 1, 0): 281 - 265,
    (0, 0, 1): 2151 - 1291,
    (1, 0, 1): 279 - 265,
    (0, 0, 0): 9970 - 860,
    (1, 0, 0): 67 - 14,
}


def paper_label_sets():
    """Return (positive-only original, GPT-5.4, Qwen3-32B) qrels with the published counts."""
    orig, gpt, qwen = {"q": {}}, {"q": {}}, {"q": {}}
    for (o, g, w), count in JOINT_COUNTS.items():
        for _ in range(count):
            did = f"d{len(gpt['q'])}"
            if o:
                orig["q"][did] = 1
            gpt["q"][did] = g
            qwen["q"][did] = w
    return orig, gpt, qwen
