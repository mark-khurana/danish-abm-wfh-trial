import torch
import numpy as np
import re
import torch.nn.functional as F

from agent_torch.core.helpers import get_by_path
from agent_torch.core.substep import SubstepAction
try:
    from agent_torch.core.llm.backend import LangchainLLM
except ImportError:
    LangchainLLM = None
from agent_torch.core.distributions import StraightThroughBernoulli

from agent_torch.core.decorators import with_behavior


@with_behavior
class MakeIsolationDecision(SubstepAction):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.device = torch.device(self.config["simulation_metadata"]["device"])
        self.mode = self.config["simulation_metadata"]["EXECUTION_MODE"]
        self.num_agents = self.config["simulation_metadata"]["num_agents"]

        self.st_bernoulli = StraightThroughBernoulli.apply


    def _generate_one_hot_tensor(self, timestep, num_timesteps):
        timestep_tensor = torch.tensor([timestep])
        one_hot_tensor = F.one_hot(timestep_tensor, num_classes=num_timesteps)

        return one_hot_tensor.to(self.device)

    def forward(self, state, observation):
        ages = get_by_path(state, re.split("/", self.input_variables["age"]))
        n = ages.shape[0]
        if self.mode == "heuristic":
            will_isolate = torch.rand(n, 1).to(self.device)
        else:
            if self.behavior is None:
                will_isolate = torch.rand(n, 1).to(self.device)
            else:
                will_isolate = self.behavior(observation)

        if hasattr(self, 'output_variables') and self.output_variables:
            output_key = self.output_variables[0]
        else:
            output_key = "isolation_decision"

        return {output_key: will_isolate}
