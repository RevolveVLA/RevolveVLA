"""The `live.rules` of the episode to come, given to its evaluator (revolve_common.episode_rules) as its parameter `rules`, set
and answered before the episode starts. The evaluator drops them once that episode has taken them, and on a reset."""
from __future__ import annotations

import json
from typing import Any, Mapping

SERVICE, TIMEOUT_S = "/evaluator/set_parameters", 10.0


def send(client: Any, rules: Mapping) -> None:
    """RuntimeError when the evaluator does not take them: a supervised episode never runs without its rules unnoticed."""
    from rcl_interfaces.srv import SetParameters
    from rclpy.parameter import Parameter
    service = client.node.create_client(SetParameters, SERVICE)
    try:
        if not service.wait_for_service(timeout_sec=TIMEOUT_S):
            raise RuntimeError(f"live.rules: no {SERVICE}")
        parameter = Parameter("rules", value=json.dumps(rules)).to_parameter_msg()
        answer = service.call_async(SetParameters.Request(parameters=[parameter]))
        if not client.wait_for(answer.done, TIMEOUT_S):
            raise RuntimeError(f"live.rules: {SERVICE} timed out")
        if not (result := answer.result().results[0]).successful:
            raise RuntimeError(f"live.rules: the evaluator refused them: {result.reason}")
    finally:
        client.node.destroy_client(service)
