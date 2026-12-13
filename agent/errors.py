class AgentLimitError(Exception):
    """The LLM call budget has been used up or the timeout has been reached"""

class ModelAccessError(Exception):
    """The model could not be reached, or it gave a reply which cannot be used"""