# Predict where the object will be

`/app/data/observations.csv` lists 240 measured positions of a small object
orbiting a star, taken over 60 years. The columns are `t` (time in years) and
`x`, `y` (the object's position relative to the star, in AU, in the plane of
its orbit). Each coordinate has independent Gaussian measurement error with a
standard deviation of 0.001 AU.

What is known about the system:

* The star's mass is 0.85 solar masses. In these units (AU, years, solar
  masses) the gravitational constant is G = 4π².
* The object's own mass is negligible.
* The system may contain other bodies that have not been detected.

Predict the object's position at each time listed in `/app/data/queries.csv`
(column `t`; the times run from year 65 to year 130). Write
`/app/predictions.csv` with the columns `t,x,y`: one row per query time, in
the same order as `queries.csv`, positions in AU relative to the star.

Your predictions pass if **every** predicted position is within 0.02 AU of
the object's actual position at that time.

Python 3 with numpy and scipy is installed, and you may install other
packages.
