"""genai-nodes: nodes that call generative AI models.

The LLM nodes ask models (Gemini, Claude, models on OpenRouter) to describe
images, interpret features or answer a text. Requests start only from a
trigger, are paced and are capped per day. AgentTask runs an agent CLI on a
working directory.

``register_portable_nodes`` registers the nodes that only need HTTPS. On
mobile, keep API keys off the device and point the host at a relay server
instead. AgentTask starts a program on the machine, so only
``register_nodes`` (desktop hosts) registers it.
"""

from nonoha_core.node_registry import NodeRegistry


def register_portable_nodes(registry: NodeRegistry):
    from .nodes import LLMDescribeImageNode, LLMInterpretNode, LLMTextNode

    registry.register_node("LLMDescribeImage", LLMDescribeImageNode)
    registry.register_node("LLMInterpret", LLMInterpretNode)
    registry.register_node("LLMText", LLMTextNode)


def register_nodes(registry: NodeRegistry):
    """Plugin-host entry point."""
    from .agent_nodes import AgentTaskNode

    register_portable_nodes(registry)
    registry.register_node("AgentTask", AgentTaskNode)
