//! The flat chart that the land and the waves are functions of, and where its points lie in the world.

use orr_math::{Affine3, DVec2, DVec3, Mat3};

use crate::tiles::Map;
use crate::{Error, Result};

/// Where the water rests: a plane, or a planet's sphere, with a flat chart of it that the land's
/// heights and the waves are functions of. The land's own points are the chart's: m along its x and z,
/// and in y the height over the rest surface.
///
/// The chart of a sphere is its stereographic projection from the point opposite
/// [`origin`](Self::origin). It keeps angles, so waves keep their shape and slopes wherever they
/// are, as slopes of the land do, and lengths near the origin: a meter of the chart is $1/(1 + (d/2R)^2)$ m of the surface
/// $d$ m of the chart away, 0.6% less at 1000 km. Waves and hills are that much smaller
/// there. Keep the
/// viewer within a quarter of the way around the sphere of the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chart {
    /// The world point at the chart's (0, 0), on the water's rest surface.
    pub origin: DVec3,
    /// The zenith at the origin, unit length.
    pub up: DVec3,
    /// Where the chart's x runs at the origin, unit length and square to `up`; its z runs along
    /// `x` cross `up`.
    pub x: DVec3,
    /// The sphere's radius, m; infinite for a plane.
    pub radius: f64,
}

impl Default for Chart {
    /// The plane of world y 0, its chart's axes the world's x and z.
    fn default() -> Self {
        Self::sphere(DVec3::ZERO, f64::INFINITY)
    }
}

impl Chart {
    /// The sphere of `radius` m under `origin`, whose zenith is world y, its chart's axes the
    /// world's x and z.
    pub const fn sphere(origin: DVec3, radius: f64) -> Self {
        Self {
            origin,
            up: DVec3::Y,
            x: DVec3::X,
            radius,
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        let unit = |v: DVec3| (v.length() - 1.0).abs() < 1e-6;
        if self.radius.is_nan() || self.radius <= 0.0 {
            return Err(Error::Input("the water's radius is above 0 m"));
        }
        if !(unit(self.up) && unit(self.x) && self.up.dot(self.x).abs() < 1e-6) {
            return Err(Error::Input(
                "the water's axes are unit length and square to each other",
            ));
        }
        Ok(())
    }

    /// One over the sphere's diameter, 1/m; 0 for a plane.
    pub(crate) fn curvature(&self) -> f64 {
        0.5 / self.radius
    }

    /// The world point `height` m above the rest surface at `at` of the chart, m.
    pub fn world(&self, at: DVec2, height: f64) -> DVec3 {
        let [_, up, _] = self.axes(at);
        let k = self.curvature();
        let m = 1.0 + (k * at).length_squared();
        let z = self.x.cross(self.up);
        self.origin
            + (self.x * at.x + z * at.y - self.up * (k * at.length_squared())) / m
            + up * height
    }

    /// The point of the chart under or over world point `p`, m, and its height above the rest
    /// surface, m.
    pub fn locate(&self, p: DVec3) -> (DVec2, f64) {
        let v = p - self.origin;
        let z = self.x.cross(self.up);
        let inverse = 1.0 / self.radius;
        let y = v.dot(self.up);
        // The distance from the sphere's center over its radius.
        let rho =
            ((1.0 + y * inverse).powi(2) + (v.length_squared() - y * y) * inverse.powi(2)).sqrt();
        (
            DVec2::new(v.dot(self.x), v.dot(z)) * (2.0 / (rho + 1.0 + y * inverse)),
            (2.0 * y + v.length_squared() * inverse) / (rho + 1.0),
        )
    }

    /// World point `p` as the land has it: its chart's point in x and z, and its height over the rest
    /// surface in y, m.
    pub fn land(&self, p: DVec3) -> DVec3 {
        let (at, height) = self.locate(p);
        DVec3::new(at.x, height, at.y)
    }

    /// Whether the land's points are the world's own.
    pub(crate) fn is_world(&self) -> bool {
        *self == Self::default()
    }

    /// Meters of the rest surface per meter of the chart at `at`, m.
    pub fn scale(&self, at: DVec2) -> f64 {
        1.0 / (1.0 + (self.curvature() * at).length_squared())
    }

    /// The world directions the chart's x, the zenith and the chart's z have at `at`, m: a
    /// right-handed frame.
    pub fn axes(&self, at: DVec2) -> [DVec3; 3] {
        let z0 = self.x.cross(self.up);
        let c = self.curvature() * at;
        let m = 1.0 + c.length_squared();
        // The rotation that takes the origin's zenith to this one's the short way.
        let toward = (self.x * c.x + z0 * c.y) * (2.0 / m);
        let up = self.up * ((2.0 - m) / m) + toward;
        [self.x - (up + self.up) * c.x, up, z0 - (up + self.up) * c.y]
    }
}

/// What stands for a plane's radius where a planet's center has to lie somewhere, m: over the widest
/// land that f64 holds to a millimeter, a sphere so large is flat.
const FLAT: f64 = 1e16;

/// A map whose x runs along the chart's and whose y runs against its z.
impl Map for Chart {
    fn center(&self) -> DVec3 {
        self.origin - self.up * self.radius()
    }

    fn radius(&self) -> f64 {
        self.radius.min(FLAT)
    }

    fn position(&self, at: DVec2, height: f64) -> DVec3 {
        self.world(DVec2::new(at.x, -at.y), height)
    }

    fn up(&self, p: DVec3) -> DVec3 {
        let (at, _) = self.locate(p);
        self.axes(at)[1]
    }
}

/// What places the water around the viewer this frame, from
/// [`OceanPatches::follow`](crate::ocean::OceanPatches::follow).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// The anchor of the transform group that holds the water's transform.
    pub anchor: DVec3,
    /// The water's transform, relative to `anchor`.
    pub transform: Affine3,
}

/// The frame the water's positions are relative to: on the rest surface at a point of the chart,
/// x and z along the chart's there and y the zenith.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Here {
    pub at: DVec2,
    pub origin: DVec3,
    pub axes: [DVec3; 3],
}

impl Here {
    pub(crate) fn new(chart: &Chart, at: DVec2) -> Self {
        Self {
            at,
            origin: chart.world(at, 0.0),
            axes: chart.axes(at),
        }
    }

    pub(crate) fn placement(&self) -> Placement {
        let [x, y, z] = self.axes.map(DVec3::as_vec3);
        Placement {
            anchor: self.origin,
            transform: Affine3::from_mat3(Mat3::from_cols(x, y, z)),
        }
    }

    /// The rows of the transform from this frame into `other`.
    pub(crate) fn into(self, other: &Self) -> [[f32; 4]; 3] {
        let from = self.origin - other.origin;
        other.axes.map(|a| {
            let [x, y, z] = self.axes.map(|b| b.dot(a) as f32);
            [x, y, z, from.dot(a) as f32]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chart_lies_on_the_sphere_and_keeps_angles() {
        let chart = Chart {
            origin: DVec3::new(10.0, -20.0, 30.0),
            up: DVec3::new(0.6, 0.0, 0.8),
            x: DVec3::new(0.0, 1.0, 0.0),
            radius: 6.36e6,
        };
        let center = chart.origin - chart.up * chart.radius;
        for at in [
            DVec2::ZERO,
            DVec2::new(3.0, -4.0),
            DVec2::new(4e5, 1e6),
            DVec2::new(-9e6, 5e6),
        ] {
            let p = chart.world(at, 0.0);
            assert!((p.distance(center) - chart.radius).abs() < 1e-8);
            let [x, up, z] = chart.axes(at);
            assert!(up.distance((p - center).normalize()) < 1e-12);
            assert!(x.cross(up).distance(z) < 1e-12);
            // Steps along the chart run along its axes, as long as its scale says.
            let step = 1.0;
            for (d, axis) in [(DVec2::X, x), (DVec2::Y, z)] {
                let moved = (chart.world(at + d * step, 0.0) - chart.world(at - d * step, 0.0))
                    / (2.0 * step);
                assert!(
                    moved.distance(axis * chart.scale(at)) < 1e-7,
                    "{at} {moved}"
                );
            }
            for height in [0.0, 2.0, 4e5] {
                let (back, h) = chart.locate(chart.world(at, height));
                assert!(
                    back.distance(at) < 1e-7 && (h - height).abs() < 1e-7,
                    "{at} {height}"
                );
            }
        }
        let (at, h) = Chart::default().locate(DVec3::new(1.0, 2.0, 3.0));
        assert_eq!((at, h), (DVec2::new(1.0, 3.0), 2.0));
        assert_eq!(Chart::default().world(at, h), DVec3::new(1.0, 2.0, 3.0));
    }
}
