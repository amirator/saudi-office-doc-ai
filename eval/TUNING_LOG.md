# Tuning log (dev data only: CORD validation 40 + SROIE train 40)

Every tuning run is appended by scripts/tune_dev.py. Test ids are never read here (sodai.splits.assert_dev_only).

| tag | provider | set | docs | field norm acc | doc pass | review P/R | per field | wall | change |
|---|---|---|---|---|---|---|---|---|---|
| rules-v0 | regex-ocr-rules | cord_dev | 40 | 0.744 | 0.675 | 0.86/0.92 | total 31/40, subtotal 19/24, tax 11/18 | 0s | baseline as first written |
| rules-v0 | regex-ocr-rules | sroie_dev | 40 | 0.575 | 0.200 | 1.00/0.19 | vendor 14/40, date 30/40, total 25/40 | 0s | baseline as first written |
| rules-v1 | regex-ocr-rules | cord_dev | 40 | 0.744 | 0.675 | 0.86/0.92 | total 31/40, subtotal 19/24, tax 11/18 | 0s | date regex boundaries + date-keyword line first; rounded-total keywords first; vendor norm space-insensitive |
| rules-v1 | regex-ocr-rules | sroie_dev | 40 | 0.567 | 0.125 | 1.00/0.17 | vendor 25/40, date 16/40, total 27/40 | 0s | date regex boundaries + date-keyword line first; rounded-total keywords first; vendor norm space-insensitive |
| rules-v2 | regex-ocr-rules | cord_dev | 40 | 0.744 | 0.675 | 0.86/0.92 | total 31/40, subtotal 19/24, tax 11/18 | 0s | fix: date allowed after ':'; no digit or separator adjacent |
| rules-v2 | regex-ocr-rules | sroie_dev | 40 | 0.658 | 0.300 | 1.00/0.21 | vendor 25/40, date 27/40, total 27/40 | 0s | fix: date allowed after ':'; no digit or separator adjacent |
| rules-v3 | regex-ocr-rules | cord_dev | 40 | 0.744 | 0.675 | 0.86/0.92 | total 31/40, subtotal 19/24, tax 11/18 | 0s | dates: same separator, 4-digit year may be glued to time, month names with '/' |
| rules-v3 | regex-ocr-rules | sroie_dev | 40 | 0.742 | 0.400 | 1.00/0.25 | vendor 25/40, date 37/40, total 27/40 | 0s | dates: same separator, 4-digit year may be glued to time, month names with '/' |
| rules-v4 | regex-ocr-rules | cord_dev | 40 | 0.805 | 0.725 | 0.82/0.82 | total 33/40, subtotal 20/24, tax 13/18 | 0s | keywords: total/tax not glued to letters (6Total), pajak, net sales as subtotal |
| rules-v4 | regex-ocr-rules | sroie_dev | 40 | 0.742 | 0.400 | 1.00/0.25 | vendor 25/40, date 37/40, total 27/40 | 0s | keywords: total/tax not glued to letters (6Total), pajak, net sales as subtotal |
| rules-v5 | regex-ocr-rules | cord_dev | 40 | 0.805 | 0.725 | 0.82/0.82 | total 33/40, subtotal 20/24, tax 13/18 | 0s | review rule: vendor+date+total required on SROIE/CORU (total only on CORD) |
| rules-v5 | regex-ocr-rules | sroie_dev | 40 | 0.742 | 0.400 | 1.00/0.29 | vendor 25/40, date 37/40, total 27/40 | 0s | review rule: vendor+date+total required on SROIE/CORU (total only on CORD) |
| llama-v1 | llama-qwen2.5-1.5b-instruct-q4_k_m | cord_dev | 40 | 0.768 | 0.650 | 0.71/0.71 | total 32/40, subtotal 20/24, tax 11/18 | 221s | prompt v1: field cue words, date format hint, synthetic one-shot example |
| llama-v1 | llama-qwen2.5-1.5b-instruct-q4_k_m | sroie_dev | 40 | 0.675 | 0.325 | 0.95/0.70 | vendor 24/40, date 30/40, total 27/40 | 591s | prompt v1: field cue words, date format hint, synthetic one-shot example |
| rules-v6 | regex-ocr-rules | cord_dev | 40 | 0.805 | 0.725 | 0.82/0.82 | total 33/40, subtotal 20/24, tax 13/18 | 0s | norm_date + baseline: same separator required; 2-digit year glued to time (02/03/1805:16) |
| rules-v6 | regex-ocr-rules | sroie_dev | 40 | 0.758 | 0.400 | 1.00/0.25 | vendor 25/40, date 39/40, total 27/40 | 0s | norm_date + baseline: same separator required; 2-digit year glued to time (02/03/1805:16) |
| rules-v7 | regex-ocr-rules | cord_dev | 40 | 0.805 | 0.725 | 0.82/0.82 | total 33/40, subtotal 20/24, tax 13/18 | 0s | norm_date: allow a date right after '-' (REG#19-10/03/2018) |
| rules-v7 | regex-ocr-rules | sroie_dev | 40 | 0.758 | 0.400 | 1.00/0.25 | vendor 25/40, date 39/40, total 27/40 | 0s | norm_date: allow a date right after '-' (REG#19-10/03/2018) |
| llama-v2 | llama-qwen2.5-1.5b-instruct-q4_k_m | cord_dev | 40 | 0.768 | 0.625 | 0.75/0.80 | total 32/40, subtotal 20/24, tax 11/18 | 319s | prompt v2: v1 + total is never cash/change (CASH/Tunai/Bayar/Kembali/الباقي) |
| llama-v2 | llama-qwen2.5-1.5b-instruct-q4_k_m | sroie_dev | 40 | 0.708 | 0.350 | 0.95/0.73 | vendor 26/40, date 30/40, total 29/40 | 343s | prompt v2: v1 + total is never cash/change (CASH/Tunai/Bayar/Kembali/الباقي) |

**Frozen 2026-12-07 09:26 (Asia/Riyadh):** prompt v2 (`PROMPT_VERSION = "v2"`), rules baseline as of rules-v7, frozen
arithmetic rule, review rule (required fields + grounding). No changes after this point; held-out runs start next.
Note: dev scores for earlier tags were computed with the normaliser of that moment; later `norm_date` fixes apply to both systems.
