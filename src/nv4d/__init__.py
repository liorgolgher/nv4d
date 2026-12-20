"""nv4d: analysis of 4D (volumetric, time-resolved) neurovascular two-photon recordings.

Conventions used throughout the package
---------------------------------------
* Volumes are ``(z, y, x)`` arrays; movies are ``(t, z, y, x)``.
* ``spacing`` is always ``(dz, dy, dx)`` in micrometres.
* PySight writes ``(t, lines, columns, z)``; :mod:`nv4d.io` converts on read, so no other
  module needs to know about the on-disk axis order.
"""

__version__ = "0.1.0"
