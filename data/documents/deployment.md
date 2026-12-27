# Application deployment

The application is deployed on Kubernetes using Docker containers.

## From image to running application

A Docker image packages the application and its dependencies. Kubernetes runs containers from that image inside Pods. A release can be identified by comparing the image expected for the release with the image running in each Pod.

## Example release checklist

For an application managed by a Kubernetes Deployment, use the following checks during a rollout.

1. Confirm the target cluster and namespace.
2. Record the current image version and the intended replacement.
3. Apply the release through the project's deployment process.
4. Follow the rollout and check whether the new Pods become ready.
5. Run a small application test and compare the result with the expected behavior.

## Inspecting a rollout

Replace the placeholders with the namespace, Deployment name, and Pod name for the environment under review.

```sh
kubectl -n <namespace> rollout status deployment/<deployment>
kubectl -n <namespace> get pods
kubectl -n <namespace> describe pod <pod>
kubectl -n <namespace> logs <pod> --previous
```

The rollout status shows progress across the Deployment. The Pod description includes events for an individual Pod. The final command retrieves logs from the previous container instance when one exists.

## Troubleshooting startup failures

- **ImagePullBackOff** means Kubernetes is retrying an image download. Check the image name, version, and registry access in the Pod events.
- **CrashLoopBackOff** means the container has repeatedly exited. Review the previous instance's logs for startup errors or missing configuration.
- **Running but unready** means the Pod has started but is not ready to serve traffic. If a readiness probe is configured, inspect its failure messages.

After a fix, repeat the rollout check and application test. Record which image passed both checks for future release comparisons.
