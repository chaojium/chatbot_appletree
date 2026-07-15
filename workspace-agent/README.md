# APPLETREE APR Public Health Analyst

This folder is a handoff package for creating the ChatGPT Workspace Agent manually in Agent Studio when the Workspace Agents mutation tools are not available in Codex.

## Agent Details

- **Name:** APPLETREE APR Public Health Analyst
- **Description:** Answers questions about APPLETREE APR reports using only the attached state APR PDFs, with state validation and citations.
- **Primary surface:** ChatGPT ad hoc conversations
- **Knowledge source:** the 30 APPLETREE APR PDF files from the APR review folder
- **External actions:** none
- **Web search:** do not use for APR answers

## Builder Steps

1. Open Agent Studio.
2. Create a new Workspace Agent.
3. Use the name and description above.
4. Paste `instructions.md` into the agent instructions.
5. Add the starter prompts from `starter-prompts.md`.
6. Upload all PDFs listed in `pdf-upload-list.txt` under the agent Knowledge / Files area.
7. Keep the agent read-only; do not attach apps for sending, posting, or writing.
8. Test with the prompts in `test-plan.md`.

Do not upload API keys, Azure secrets, subscription keys, local source code, or the local RAG app files as agent knowledge.

