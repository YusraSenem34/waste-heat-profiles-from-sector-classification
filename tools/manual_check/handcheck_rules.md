# Hand-check rules for MaStR WZ 2025 labels

Used for the hand-check sample (seed 2026). The same text is in the README sheet of handcheck_sample.xlsx.

**Goal.** Measure how often the MaStR WZ 2025 label is right. Your result is the main evidence for label quality in the thesis.

**What is 'right'.** The label is right if its DIVISION (2 digits) matches the company's MAIN economic activity. Main activity = the activity that contributes most to value added (NACE principle). If that cannot be judged, use the activity the company presents as its core business (first / most prominent on its website).

**Step 1 (blind).** Open the website (column 'website') and read the business purpose and the website excerpt. Decide the main activity and write the 2-digit division in 'my_division' (group in 'my_group' if you are sure). Do NOT look at the MaStR columns yet: they are hidden (grouped) on purpose.

**Step 2 (reveal).** Only after step 1: click the [+] above the hidden columns to show the MaStR label. Then fill 'verdict', and 'correct_division' if the label is wrong.

**Verdict: correct.** MaStR division = main activity division.

**Verdict: wrong.** MaStR division describes another activity than the main one. Write the right division in 'correct_division'.

**Verdict: ambiguous.** The company has two or more substantial activities; the MaStR division is one of them but not clearly the main one (e.g. casting AND machining metal: 24 vs 25).

**Verdict: cannot decide.** Not enough information (no working website, only a town or group website, no purpose text, nothing found).

**Special cases.** Production beats trade if the company makes the goods it sells. Energy project companies (solar/wind/biogas park GmbH) -> 35. A pure holding or head office of a group -> code it as such (64 / 70), even if the group is industrial. A town or municipal website instead of the company's own -> use name and purpose; if still unclear: 'cannot decide'.

**Sources.** Use only public information: the company website, the business purpose, the company's own pages elsewhere (e.g. Wikipedia). If you use a source other than the website / purpose, paste its address into 'comment'.

**Time.** About 3-5 minutes per company. Do not spend longer: choose 'cannot decide' instead.

**Second person.** Rows with double_check = yes are also in handcheck_second_coder.xlsx. The second person codes them WITHOUT seeing your answers.

**Lists.** Sheet 'wz2025_list' lists all WZ 2025 divisions and groups (German names from the MaStR data).
