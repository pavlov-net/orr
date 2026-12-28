/// orr_terrain's Slang API, which apps' kernels load with `import orr_terrain;`: what an app's
/// ground tells a field of grass, what the ground takes of its land, and the ocean's surface at a point.
module orr_terrain;

__exported import orr_terrain.chart;
__exported import orr_terrain.grass.inputs;
__exported import orr_terrain.ground.height_map;
__exported import orr_terrain.ground.height_tiles;
__exported import orr_terrain.ground.land_inputs;
__exported import orr_terrain.ground.lattice;
__exported import orr_terrain.ocean.waves;
