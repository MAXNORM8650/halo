"""Loop plugin registration for vLLM.

Entry point target: ``vllm.general_plugins = {loop = "loopvllm:register"}``. Registering is idempotent.
"""

from vllm.model_executor.models.registry import ModelRegistry


def register():
    ModelRegistry.register_model(
        "Qwen3_5LoopForConditionalGeneration",
        "loopvllm.qwen35_loop:Qwen3_5LoopForConditionalGeneration",
    )
    ModelRegistry.register_model("Qwen3RalstonForCausalLM", "loopvllm.qwen3_loop:Qwen3RalstonForCausalLM")
