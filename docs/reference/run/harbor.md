# Harbor

Runs mini-swe-agent on [Harbor](https://github.com/harbor-framework/harbor) tasks. The agent runs on the host and
only its commands run in the Harbor sandbox. Install with `pip install mini-swe-agent[harbor]` and select the agent
in the Harbor job config:

```yaml
agents:
  - import_path: minisweagent.run.extra.harbor:HostMiniSweAgent
    model_name: hosted_vllm/my-model
    kwargs:
      config_file: [mini, terminal]  # config specs, merged in order as for `mini -c`
      api_base: http://localhost:8000/v1
```

The trajectory is saved as `mini-swe-agent.trajectory.json` in the trial's agent directory.
To check the trajectories of a job, run `python -m minisweagent.run.extra.harbor_check <job dir>`.

!!! warning

    Harbor's `trajectory.json` does not contain the model's `reasoning_content`.
    Build training data from `mini-swe-agent.trajectory.json`.

::: minisweagent.run.extra.harbor

{% include-markdown "../../_footer.md" %}