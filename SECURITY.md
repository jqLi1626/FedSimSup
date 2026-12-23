# Security and privacy note

FedSimSup is a research simulator. It models the fact that supervisors and raw
examples remain local, but the reference code does not implement cryptographic
secure aggregation, differential privacy, authentication, or encrypted
transport. Do not use it with sensitive data in production without adding and
auditing those protections for your threat model.

Please do not commit raw client data, credentials, checkpoints, or generated
experiment artifacts. Report security issues privately to the repository owner.
