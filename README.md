# Argumentative Decision Support System

ADSS extracts arguments and signed relations from a narrative. Reviewers can edit the graph and recompute the claim using Intrinsic-Strength Bipolar Propagation (ISBP). This prototype evaluates binary questions. The fictional lumbar example demonstrates the interface only. The system has no clinical or legal validation.

## Reproduce the fixed-graph comparison

Use Python 3.12 from this directory. The offline comparison requires only Pydantic and the Python standard library. In a fresh virtual environment run

    python -m pip install pydantic==2.13.4
    python compare.py

The script overwrites scores.csv and summary.csv. It rejects cyclic inputs and checks the production ISBP solver against the archived scores and an exact rational implementation within 1e-12. It checks every forced label and referral and evaluates DF-QuAD and the Quadratic Energy equilibrium on the same DAGs. No language model or benchmark download is needed. The online dashboard uses ISBP.

| Task | Cases | ISBP correct | DF-QuAD correct | QE correct |
| --- | ---: | ---: | ---: | ---: |
| Hearsay | 94 | 80 | 78 | 79 |
| Contract NLI confidentiality | 82 | 77 | 78 | 78 |

graphs.json stores the case key, reference label, archived ISBP score and decisions, base strengths and signed edges. Confidence is retained as metadata. Scores use decimal inputs converted to fractions, then exported as floats. A score of 0.5 or greater gives Yes and the closed interval [0.45, 0.55] flags review. In scores.csv delta is an absolute shift from ISBP. A gain corrects an ISBP error. The df_bound and certified fields refer only to ISBP versus DF-QuAD and are repeated for each rule. A certificate guarantees agreement, regardless of correctness. Results are descriptive and conditional on a single extraction per case.

reports/ contains the earlier locked benchmark outputs in CSV form. Hearsay 0023, 0049, 0059 and Contract NLI 0012, 0013, 0020, 0039 were seen in development. The archive test checks the results with these seven cases removed. Original legal narratives, raw generations and local caches are excluded.

## Application and tests

    python -m pip install -r requirements.txt
    python -m pytest -q
    python -m streamlit run src/dashboard/app.py

Select Replay Qwen extraction (6 arguments). The saved case gives Yes at 0.5523065. Set the intrinsic strength of a5 to 0.70 and apply the change. The new score 0.5448065 triggers review with the same forced label. This path does not query Qwen.

## Optional new model runs

Load qwen/qwen3.6-35b-a3b in LM Studio and enable the local server at http://127.0.0.1:1234/v1. Inspect configs/config.yaml and the suite options first. This example launches a single Hearsay case and writes separate artifacts.

    python scripts/run_evaluation_suite.py --help
    python scripts/run_evaluation_suite.py --suite hearsay --backend lmstudio --max 1 --out artifacts/smoke --save-predictions

Live evaluation requires access to the selected LegalBench tasks and the model. Rerunning extraction may yield different graphs. Keep model logs, credentials, private narratives and caches out of version control.

## Sources and reuse

- [LegalBench](https://huggingface.co/datasets/nguha/legalbench) by Guha et al. See the upstream task terms for Hearsay and Contract NLI confidentiality of agreement.
- [Rago et al., KR 2016](https://dblp.org/rec/conf/kr/RagoTAB16.html) for DF-QuAD.
- [Potyka, KR 2018](https://dblp.org/rec/conf/kr/Potyka18.html) and [AAMAS 2019](https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p1722.pdf) for Quadratic Energy and modular semantics.

No new software license is granted in this snapshot. Third-party materials retain their own terms.
