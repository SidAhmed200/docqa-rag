# Docker basics

Docker packages an application and its dependencies into an image. A container is a running instance of an image. Containers share the host kernel, which makes them much lighter than virtual machines.

A Dockerfile describes how to build an image, layer by layer. Multi-stage builds keep the final image small by copying only the build artifacts into a minimal base image. Running the application as a non-root user inside the container reduces the impact of a compromise.

Docker Compose starts several containers together from a single YAML file, for example an API and its PostgreSQL database. Volumes persist data outside the container lifecycle.
