"""A robot world for voice-commanded tasks (setting A of docs/WORLDSIM.md): an off-camera user talks to a robot arm;
the agent sees the robot's head camera, hears the user and acts through skill calls.

- ``scene``: the explicit physical state and its tick (``TabletopScene``, kinematic, pure Python);
- ``render``: the head camera — rasterized RGB + depth + segmentation, and the backends that make the agent's frames
  (``NativeRender``; ``CosmosTransfer``, a client of a Cosmos-Transfer render server, each chunk checked against the state);
- ``node``: ``RobotWorld``, the node that runs skills as cuttable motion segments and publishes camera frames, world
  events and the user's view;
- ``refer``: what the picture shows as data, and how the user names an object in it;
- ``behaviours`` / ``source``: the user's reactions to what it sees, and its lines;
- ``tasks`` / ``score`` / ``agents``: the task generator, the outcome scorer, a VLM agent and a rule-based baseline.

The plugins are in ``plugins.builtin.world``; the bundle is ``robot_voice``.
"""
