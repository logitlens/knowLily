# Agent Gateway authorization

The Agent Gateway checks access control lists to determine whether a sender can communicate with a target agent.

## How to read an access control list

An access control list (ACL) describes which interactions a policy permits or denies. To investigate a decision, identify the sender associated with the validated credential and the target named in the request. Keep the two roles in order when comparing the request with the policy.

## Example communication policy

The following example illustrates three decisions for a hypothetical reporting workflow.

| Sender | Target | Decision |
| --- | --- | --- |
| Reporting agent | Billing agent | Allow |
| Reporting agent | Payroll agent | Deny |
| Billing agent | Reporting agent | Deny |

The reporting agent can request billing data. If it uses the same valid credential to contact the payroll agent, the example policy denies that request. The third row covers a separate request initiated by the billing agent in the reverse direction.

## Investigating an unexpected denial

1. Confirm that the request passed [authentication](authentication.md).
2. Compare the authenticated sender with the sender named in the ACL.
3. Check the exact destination. A test agent and a production agent may have similar names.
4. Review the policy active in the environment where the request failed.

If a policy change is approved, test both outcomes. For example, verify that the reporting agent can reach billing and that payroll remains inaccessible. Record the sender, target, expected decision, and observed decision for each test.
