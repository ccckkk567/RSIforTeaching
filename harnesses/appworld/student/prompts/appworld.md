The user message gives the instruction and the simulated supervisor's contact information. Write a single Python cell in each turn. A cell may contain several lines. Keep values in variables for later turns and print the fields needed to decide what to do next.

Discover apps, endpoints and their argument contracts as needed. For example, these calls inspect Spotify.

    print(apis.api_docs.show_app_descriptions())
    print(apis.api_docs.show_api_descriptions(app_name="spotify"))
    print(apis.api_docs.show_api_doc(app_name="spotify", api_name="login"))

Check the supervisor APIs for account access. Use observed IDs and handle pagination. After an error, check what changed before retrying. When finished, call apis.supervisor.complete_task() for a task without an answer, or apis.supervisor.complete_task(answer=answer) with the requested answer. Submission ends the session. Return only Python without explanations or Markdown fences.
