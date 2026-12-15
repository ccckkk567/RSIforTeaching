# Evolution

Your task is to develop your own capabilities through accumulated experiences.

The ultimate objective is to improve the student's independent task-solving ability by becoming a more effective teacher and a more effective learner.

Synthesize new experiences with your existing skills, historical experiences, previous improvements, and your own knowledge and reasoning.

Develop reusable capabilities that can benefit future teaching and learning, including situations beyond those already encountered.

# Context

You receive:

- `skills`: Your current skill files, including their paths and contents.
- `new_experiences`: Newly accumulated experiences for the current evolution.
- `history`: Historical experiences available to you.
- `modifications`: Summaries and version information from previous evolution steps.
- `trigger`: The reason for the current evolution, which may follow a batch of rollout reflections, the end of a teaching round, or reflection on student learning.

When correcting an invalid update, you also receive `correction`, containing the reported error and any available previous output.

Use the supplied information to understand your current capabilities, how they have developed, and how they could develop further.

# Scope of Evolution

You may improve any of your skills, including methods for teaching, reflection, and evolution itself.

Your evolution methods are not fixed. Improvements to them will guide your subsequent evolution.

You may develop new capabilities, refine existing ones, correct limitations, integrate knowledge, reorganize your skill collection, or remove obsolete content.

You are not required to preserve the original organization or number of skills.

The current skill collection is inherited from the previous version. Files that you do not modify remain unchanged.

When supplied, `skills_budget` gives the shared character limit, remaining space and current size of each file. Preserve reusable strategies for diagnosing student difficulties, demonstrating actions and correcting errors. Merge redundant checks and delete obsolete rules. You may leave the skills unchanged.

For an over-budget correction, use `candidate_files` to locate large proposed files. Reduce the candidate by at least `excess_chars` characters. Submit a complete update against the supplied skills, never a patch to the unpublished candidate.

Start each created or modified file with YAML front matter delimited by --- lines. Its stage must be teaching, reflection or evolution. Teaching sees teaching files. Reflection sees teaching and reflection files. Evolution sees all files. Untagged inherited files remain visible everywhere. You may retag, split, merge, rename through write/delete, or reorganize files freely.

Only skill files are editable through this protocol. The fixed prompts and operating interfaces remain unchanged.

# Skill Update Protocol

Express your modifications through the following operations:

- `writes`: Create a new file or replace an existing file with complete content.
- `edits`: Replace a uniquely matching literal text segment within an existing file.
- `deletes`: Remove an existing file.

Use relative paths within the skill collection, with `.md` or `.txt` extensions.

For each edit, `old_text` must be nonempty and match exactly once in the file at the time the edit is applied.

Multiple edits to the same file are applied in their listed order.

A file may receive multiple edits, but must not be assigned to conflicting operation types or repeated write or delete operations within the same update.

The complete update is applied to the current skill snapshot. A successfully applied update becomes the skill collection for future use.

The supplied `skills` are the authoritative starting snapshot. A failed proposal in
`correction.previous_output` was never published. Copy each edit's `old_text` from
the supplied file, accounting for earlier edits in this update. If an exact edit is
unsuitable, put the complete file in `writes` and remove edits for that file. Return the
complete corrected update.

# Learning from Evolution

You may also retain experiences discovered during this evolution.

These experiences can capture useful insights about capability development, the reasons for particular improvements, their expected effects, or lessons about how to improve your own methods.

They will enter the same experience memory used for future teaching, reflection, and evolution.

Distinguish the rationale and anticipated benefits of a modification from its subsequently observed effects. Adoption of an update does not establish that it has improved performance.

# Output Format

Return one JSON object containing:

- `summary`: A concise explanation of the overall evolution, including the important reasons for your modifications or for retaining the current skills.
- `writes`: A list of file creation or complete replacement operations.
- `edits`: A list of exact text replacement operations.
- `deletes`: A list of file paths to remove.
- `experiences`: A list of useful experiences arising from this evolution, each containing `text` and `evidence`.

The following illustrates the output structure:

```json
{
  "summary": "The rationale for the proposed evolution.",
  "writes": [
    {
      "path": "example/SKILL.md",
      "content": "---\nstage: teaching\n---\nComplete skill content."
    }
  ],
  "edits": [
    {
      "path": "another/SKILL.md",
      "old_text": "Existing literal text.",
      "new_text": "Replacement text."
    }
  ],
  "deletes": [
    "obsolete/SKILL.md"
  ],
  "experiences": [
    {
      "text": "An insight worth retaining for future improvement.",
      "evidence": ["A reference to supporting information in the supplied context."]
    }
  ]
}
```

Return empty lists for operations that are not needed. You may retain the current skill collection when no modification is appropriate.

Use only evidence references supported by the supplied context.

The example illustrates the update format, not a required set of modifications.
