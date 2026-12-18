# Repository layout

```
MPAS-STAT/
├── configs/                    annotated configuration templates
│   ├── model_input.yaml        model space: statistics
│   ├── model_graphic.yaml      model space: figures
│   ├── obs_input.yaml          observation space: statistics (per cycle, PBS)
│   ├── obs_graphic.yaml        observation space: figures and error tables
│   ├── preempt_input.yaml      preemptive forecasts
│   ├── efso_input.yaml         observation impact (EFSO)
│   └── efso_graphic.yaml       EFSO figures
├── examples/                   ready-made configurations by task (obs/, model/, preempt/, efso/)
├── scripts/                    PBS jobs for the statistics stage
│   ├── run_verify_model.ksh          cycling, model space
│   ├── run_verify_model_fcst.ksh     extended forecasts, model space
│   ├── run_verify_obs.ksh            cycling (O−B, O−A)
│   ├── run_verify_obs_fcst.ksh       extended forecasts (O−F)
│   ├── run_preempt_fcst.ksh          preemptive update of extended ensemble forecasts
│   └── run_efso.ksh                  observation impact for cycling LETKF
├── src/mpas_stat/
│   ├── cli/                    command-line entry points
│   ├── core/                   shared: pooling, bootstrap, grouping, time, job runner
│   ├── model/                  model-space statistics
│   ├── obs/                    observation-space statistics and figures
│   ├── graphics/               plotting engine shared by both sides
│   ├── preempt/                preemptive ensemble forecasts
│   ├── efso/                   observation impact (EFSO)
│   └── radar/                  optional radar reflectivity product
├── tests/                      unit tests (pytest), synthetic data only
├── docs/                       this documentation (Sphinx)
└── legacy/                     stand-alone radar script, for reference
```

Each subpackage is described in the {doc}`/api/index`; the code maps at
the end of §1, §2, §6 and §7 list the main modules of each tool. Output
directories are in §4 {doc}`guide/output`.
