# Adaptive Colab status

**Last verified November 29, 2026.** The updated notebook passed the 16K and 32K cold trials on the G4. Both trials used expandable segments, logged how much GPU memory PyTorch used and reserved, and covered all required measurement phases.

| G4 trial | Checks passed | Longest input tested | Lowest free GPU memory | Lowest free during model loading |
| --- | ---: | ---: | ---: | ---: |
| 16,384 tokens | 7 of 7 | 15,360 tokens | 5,238 MiB | 7,528 MiB |
| 32,768 tokens | 7 of 7 | 31,744 tokens | 5,238 MiB | 8,848 MiB |

Each trial reserved 1,024 tokens for the reply and tested one request at a time. The lowest reading in both runs was 3,190 MiB above the 2 GiB floor. The 32K run used the exact verified 16K receipt as its prerequisite.

## Repeat a trial

Follow the [operator prompt](deliverables/colab-workstation/ADAPTIVE_16K_32K_OPERATOR_PROMPT.md) and use the [adaptive context trial notebook](deliverables/colab-workstation/GeminiColab_Workstation_Adaptive_Context_Trial.ipynb). For a future 32K run, open `g4-context-trial-handoff.json` in the approved private evidence folder. Verify the designated 16K receipt's bytes and SHA-256 before starting 32K. Receipt files, checksums, and raw measurements stay in private evidence.
