import json
from tests.policy.test_scene_trace import example, policy
from training.analysis import _scene_batch_report
step = example()
print(json.dumps(_scene_batch_report(policy(step), (step, step)), indent=2))
