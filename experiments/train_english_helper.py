
def generate_natural_monologue(rule: str, correct: str, options: list) -> str:
    """Generate a naturalistic inner monologue about the grammar rule."""
    # Split rule to get key info if possible, or just use it raw
    # Example rule: "Use 'an' before vowel sounds"
    
    thought_starters = [
        "Hmm, let me think about this.",
        "Wait, I need to check the rule here.",
        "Let's see...",
        "I'm looking at the options.",
        "Okay, the rule is key here.",
    ]
    
    analysis_templates = [
        f"I know that {rule.lower()}.",
        f"The rule says to {rule.lower()}.",
        f"I remember: {rule}.",
    ]
    
    # Simple logic simulation
    thoughts = []
    thoughts.append(random.choice(thought_starters))
    thoughts.append(random.choice(analysis_templates))
    
    thoughts.append(f"Looking at the correct answer '{correct}', it fits perfectly.")
    thoughts.append(f"So the answer must be {correct}.")
    
    return " ".join(thoughts)
