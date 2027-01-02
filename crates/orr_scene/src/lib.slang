/// orr_scene's Slang API, which apps' kernels load with `import orr_scene;`: the scene tables, hits,
/// surfaces and materials, the visibility buffer, producers, the air and the link points for
/// surfaces, displacement and drawn geometry.
module orr_scene;

__exported import orr_scene.air;
__exported import orr_scene.clay;
__exported import orr_scene.displacement;
__exported import orr_scene.drawn;
__exported import orr_scene.drawn_raster;
__exported import orr_scene.gbuffer;
__exported import orr_scene.hit;
__exported import orr_scene.material;
__exported import orr_scene.particles;
__exported import orr_scene.producer;
__exported import orr_scene.surface;
__exported import orr_scene.tables;
__exported import orr_scene.view;
__exported import orr_scene.visibility;
