from collections import defaultdict

class ResearchMemory:

    def __init__(self):

        self.sessions = defaultdict(list)

    def add_message(self, session_id: str, role: str, content: str):

        self.sessions[session_id].append({
            "role": role,
            "content": content
        })

    def get_history(self, session_id: str):

        return self.sessions[session_id]

    def format_history(self, session_id: str):

        history = self.sessions[session_id]

        text = ""

        for msg in history:

            role = msg["role"]
            content = msg["content"]

            text += f"{role}: {content}\n"

        return text


memory = ResearchMemory()