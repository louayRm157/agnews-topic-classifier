# Error Analysis Notes

## Typical confusion observed
- Business vs Sci/Tech
- World vs Business on geopolitical market news

## Example failure mode
Input:
"Apple announces record revenue after launching new AI-enabled devices."

Why it fails:
- Contains both financial vocabulary (revenue) and technology vocabulary (AI-enabled devices)
- Short text gives limited context

Mitigation attempts:
- Increased max_length from 96 to 128
- Reviewed confusion matrix cells
- Collected several ambiguous examples for manual inspection