Roboparty RPO description (23-DoF). Product of Roboparty.

- `mjcf/rpo.xml` — MuJoCo model (`meshdir` = `../meshes/`)
- `urdf/rpo.urdf` — URDF (`../meshes/*.STL`)
- `meshes/` — visual / collision STL
- `mjcf/rpo_terrain.xml`, `mjcf/rpo_stairs.xml`, `terrain_assets/`

PartyMimic reads `mjcf/rpo.xml`. Keep this directory layout so relative mesh paths stay valid.
