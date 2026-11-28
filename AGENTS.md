# Operator workflow

Perform and verify every authorized step. Keep operator participation opt-in and retain responsibility for execution. Ask for required decisions or approvals. If automation is blocked, report the specific blocker and the work that remains.

## Google Colab runtime

The operator decides when to disconnect from Google Colab and disconnects the runtime themselves. Do not prompt the operator to disconnect, delete a runtime, or shut down a GPU or model. Keep routine connection status out of progress updates, including announcements about connecting or staying connected. Mention runtime status only when the operator asks or when it directly blocks the requested work.

### GPU eligibility

Require an A100 80 GB class GPU or a higher tier permitted by the run instructions. Request only hardware at or above that floor and verify the live GPU model and measured memory on the exact notebook before setup or workload execution.

If Colab substitutes a GPU below the floor, limit work on that assignment to the checks needed to confirm the notebook and hardware. Follow the disconnect authority for that run and resume retries only after verifying that the assignment is gone. If the only available control would delete or reset the runtime, report the blocker.
