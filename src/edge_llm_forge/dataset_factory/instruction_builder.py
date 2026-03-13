"""Build instruction datasets in various formats."""

from __future__ import annotations

from edge_llm_forge.config import InstructionFormat


class InstructionBuilder:
    """Converts conversation data into different instruction-following formats."""

    def __init__(self, format: InstructionFormat = InstructionFormat.CHATML):
        """Initialize builder with target format.

        Args:
            format: Target format (Alpaca, ChatML, or Vicuna)
        """
        self.format = format

    def build(self, conversations: list[dict]) -> list[dict]:
        """Build instruction dataset from conversations.

        Args:
            conversations: List of dicts with keys: instruction, input, output

        Returns:
            List of formatted conversation dicts
        """
        return [self.build_single(conv) for conv in conversations]

    def build_single(self, conversation: dict) -> dict:
        """Build single instruction sample.

        Args:
            conversation: Dict with keys: instruction, input, output

        Returns:
            Formatted conversation dict
        """
        instruction = conversation.get("instruction", "")
        input_text = conversation.get("input", "")
        output = conversation.get("output", "")

        if self.format == InstructionFormat.ALPACA:
            # Alpaca format: return as-is
            return {
                "instruction": instruction,
                "input": input_text,
                "output": output,
            }

        elif self.format == InstructionFormat.CHATML:
            # ChatML format: convert to messages list
            user_content = instruction
            if input_text:
                user_content = f"{instruction} {input_text}".strip()

            return {
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a helpful in-car assistant.",
                    },
                    {
                        "role": "user",
                        "content": user_content,
                    },
                    {
                        "role": "assistant",
                        "content": output,
                    },
                ]
            }

        elif self.format == InstructionFormat.VICUNA:
            # Vicuna format: single string with USER/ASSISTANT markers
            user_content = instruction
            if input_text:
                user_content = f"{instruction} {input_text}".strip()

            return {
                "text": f"USER: {user_content}\nASSISTANT: {output}"
            }

        else:
            raise ValueError(f"Unsupported format: {self.format}")
