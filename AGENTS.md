# Operator workflow

Perform and verify every authorized step. Keep operator participation opt-in and retain responsibility for execution. Ask for required decisions or approvals. If automation is blocked, report the specific blocker and the work that remains.

## Google Colab runtime

The operator decides when to disconnect from Google Colab and disconnects the runtime themselves. Do not prompt the operator to disconnect, delete a runtime, or shut down a GPU or model. Keep routine connection status out of progress updates, including announcements about connecting or staying connected. Mention runtime status only when the operator asks or when it directly blocks the requested work.
