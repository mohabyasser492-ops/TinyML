# Team hand-in

The package is for the named course submission. The proposed assignments are recorded separately from completed contributions. No student or instructor approvals, peer evaluations, remote repository, venue upload or LMS submission were created.

## Final steps for the team

1. Review docs/TinyML_Team_Guide.pdf. Each student reruns their part, checks the relevant primary sources, records changes on their own account and rehearses a three-minute part. Complete docs/Contribution_record.md truthfully.
2. Check paper/team.tex. Describe each person's actual contribution in one line with CRediT roles. Keep the AI-use disclosure accurate. Confirm that the scope of AI use and academic sources is permitted. The instructions ask for previous papers but leave the rule about online material unclear. The review draws on academic arXiv records. The code and dataset links document reproducibility.
3. The source matches the supplied PDF's letter page and text area. Check it against the official course LaTeX files if provided. Recompile after edits. Keep the conclusion at or before page 8. Only include other authors and contact information if approved. The original template and review-form PDFs contain sample text.
4. Make the reviewed commit accessible to the grader. Submit the named PDF, matching LaTeX source and private repository link in the course system. Each student separately evaluates the other three students confidentially. The course calendar controls dates. The professor or grader fills the review form.
5. Rehearse the talk in talk/talk.pdf. Budget 12 minutes plus five minutes of questions. Physical board performance remains unmeasured. Do not present host timings as inference latency.

## Restore history before making changes

From the unzipped distribution root, use Git to restore the tagged snapshot to a new folder.

    git clone TinyML.bundle TinyML-review
    cd TinyML-review
    git tag --list
    git log -3 --oneline
    git status

The tag aiu-review-v2 identifies the supplied review snapshot. The old tinyml-v1.0 is archival. The clone starts on main. Its origin initially points to the offline bundle. The preparation commit identifies AI assistance. It is not a student activity record. Preserve that history. Use the team's real individual accounts for further work. After the students review and commit their changes, point origin at the approved private repository and publish the reviewed tag. Replace the example remote with the actual course URL.

    git remote set-url origin YOUR_PRIVATE_REPOSITORY_URL
    git tag -a course-final -m "Team-reviewed course submission"
    git push -u origin main
    git push origin course-final

Verify the link with a grader-accessible account and check that the tagged commit reproduces the submitted paper. Keep student identifiers private. A venue submission is optional and requires professor approval, a compliant anonymous version and the venue's own checklist. Never send the named source or the repository history to a blind review service.
