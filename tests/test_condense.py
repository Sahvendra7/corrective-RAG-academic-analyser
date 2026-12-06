from types import SimpleNamespace

from src.notebook.condense import condense, needs_condense


class ScriptedLLM:
    def __init__(self, reply="Standalone?", fail=False):
        self.reply, self.fail, self.prompts = reply, fail, []

    def invoke(self, messages):
        self.prompts.append("\n".join(m.content for m in messages))
        if self.fail:
            raise RuntimeError("boom")
        return SimpleNamespace(content=self.reply)


def test_first_question_without_pointing_words_is_not_condensed():
    assert needs_condense("What is CRAG?", False) is False


def test_pointing_word_triggers_condense():
    assert needs_condense("How was it evaluated?", False) is True
    assert needs_condense("What is CRAG?", True) is True


def test_word_match_is_whole_word():
    assert needs_condense("Explain iterative retrieval", False) is False


def test_condense_prompt_uses_three_turns_and_cuts_answers():
    turns = [(f"Q{i}?", f"A{i}" + "x" * 1000) for i in range(1, 6)]
    llm = ScriptedLLM()
    condense("and it?", turns, [], llm)
    prompt = llm.prompts[0]
    assert "Q3?" in prompt and "Q5?" in prompt
    assert "Q1?" not in prompt and "Q2?" not in prompt
    assert "x" * 401 not in prompt and "x" * 390 in prompt


def test_notes_only_contribute_titles_and_ids():
    notes = [{"title": "My title", "paper_ids": ["1234.5678"], "body": "SECRET BODY TEXT"}]
    llm = ScriptedLLM()
    condense("and it?", [("q", "a")], notes, llm)
    assert "My title" in llm.prompts[0] and "1234.5678" in llm.prompts[0]
    assert "SECRET BODY TEXT" not in llm.prompts[0]


def test_condense_uses_first_line_of_reply():
    assert condense("q?", [], [], ScriptedLLM("Line one?\nextra")) == "Line one?"


def test_condense_falls_back_on_blank_or_error():
    assert condense("orig?", [], [], ScriptedLLM("   ")) == "orig?"
    assert condense("orig?", [], [], ScriptedLLM(fail=True)) == "orig?"
    assert condense("orig?", [], [], ScriptedLLM("z" * 100000)) == "orig?"
