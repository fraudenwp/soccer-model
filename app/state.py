"""Global application state management."""

# Stored in a plain dict so it is accessible inside the lifespan context and
# route handlers without relying on global module-level state that is hard to test.
state: dict = {}
