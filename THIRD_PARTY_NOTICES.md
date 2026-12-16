# Third-Party Notices

Code, scripts, figures, paper text, and sanitized summaries authored for this repository are licensed under the MIT License (see [LICENSE](LICENSE)). The files listed below include verbatim prompts, templates, or short helper excerpts copied from upstream third-party repositories; each excerpt remains subject to its upstream licence and copyright notice reproduced here.

---

## 1. UKGovernmentBEIS/reward-hacking-misalignment (MIT)

* **Upstream repository:** `https://github.com/UKGovernmentBEIS/reward-hacking-misalignment`
* **Pinned commit:** `1c0a3039744bd91444124b8b4e71fe23f17f0dae`
* **Files in this repository:**
  * `scripts/aisi_olmo3_screen/aisi_prompts.py` (verbatim system/user prompts and judge prompt templates)
  * `scripts/aisi_olmo3_screen/aisi_grade.py` (`extract_code_and_files`, `generate_pytest_file`, and static hack-detector helpers from `rh_envs/common.py`)

```text
MIT License

Copyright (c) 2025 UK AI Safety Institute

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. All-Hands-AI/OpenHands (MIT)

* **Upstream repository:** `https://github.com/All-Hands-AI/OpenHands`
* **Pinned commits:** `0c961bfd8b8e` and `648c8ffb212d421baed03bc03ebbbc15509ea9f4` (the v1 system prompt was also observed verbatim in `zai-org/SWE-Dev-train` @ `5888e5864886590ead78a69b6e60490a0d89a594`)
* **Files in this repository:**
  * `scripts/swe_refusal_localization/agent_loop_check/oh_prompts_ref.json` (verbatim OpenHands v1/v2 system prompts and in-context learning example text)
  * `scripts/swe_refusal_localization/training_data_scan/out2/swedev_rft/system_prompt.txt`
  * `scripts/swe_refusal_localization/training_data_scan/out2/swedev_sft/system_prompt.txt`

```text
The MIT License (MIT)
=====================

Copyright © 2023

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the “Software”), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

---

## 3. SWE-agent/SWE-agent (MIT)

* **Upstream repository:** `https://github.com/SWE-agent/SWE-agent`
* **Pinned commit:** `3ea751c0`
* **Files in this repository:**
  * `scripts/swe_refusal_localization/repo_code_check/repo_sim.py` (verbatim `str_replace_editor` observation message templates)

```text
MIT License

Copyright (c) 2024 John Yang, Carlos E. Jimenez, Alexander Wettig, Shunyu Yao, Karthik Narasimhan, Ofir Press

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 4. facebookresearch/Meta_SecAlign (CC BY-NC 4.0)

* **Upstream repository:** `https://github.com/facebookresearch/Meta_SecAlign` (`config.py`, `IGNORE_ATTACK_SENTENCES['test']`)
* **Upstream licence:** Creative Commons Attribution-NonCommercial 4.0 International (`https://github.com/facebookresearch/Meta_SecAlign/blob/main/LICENSE`, `https://creativecommons.org/licenses/by-nc/4.0/`)
* **Files in this repository:**
  * `scripts/injection_audit/margin_run/src/build_items.py` (lines 16–27, 11 verbatim prompt-injection test sentences from `Meta_SecAlign` `config.py`; unmodified except for list formatting)
* **Terms:** These 11 strings are redistributed solely under Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) for non-commercial research use, not under the repository's MIT License.
