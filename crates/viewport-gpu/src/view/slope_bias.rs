//! A face's depth slope is in raster pixels. A line's width is in output pixels.
//! Keep the hardware depth test and its multisampling by rebuilding only pipelines
//! with a slope bias when the scene is rasterized larger than the output.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

type Pipeline = wgpu::RenderPipeline;
type Pipelines = HashMap<Pipeline, Pipeline>;
const CACHED_SCALES: usize = 3;

/// The model's triangle-list pipelines that may need a scaled depth slope.
pub(super) struct Descriptor<'a> {
    pub label: &'a str,
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub buffers: &'a [Option<wgpu::VertexBufferLayout<'static>>],
    pub targets: &'a [Option<wgpu::ColorTargetState>],
    pub depth: Option<wgpu::DepthStencilState>,
    pub cull: Option<wgpu::Face>,
}

fn build(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    samples: u32,
    desc: Descriptor<'_>,
    scale: f32,
) -> Pipeline {
    let (depth, push) = super::split_push(desc.depth.map(|mut depth| {
        depth.bias.slope_scale *= scale;
        depth
    }));
    let push = super::face_push(push);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(desc.label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some(desc.vertex), buffers: desc.buffers, compilation_options: super::push_options(&push) },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: desc.cull, ..Default::default() },
        depth_stencil: depth,
        multisample: wgpu::MultisampleState { count: samples.max(1), mask: !0, alpha_to_coverage_enabled: false },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(desc.fragment),
            targets: desc.targets,
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

struct Recipe {
    ordinary: Pipeline,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    samples: u32,
    label: String,
    vertex: String,
    fragment: String,
    buffers: Vec<Option<wgpu::VertexBufferLayout<'static>>>,
    targets: Vec<Option<wgpu::ColorTargetState>>,
    depth: wgpu::DepthStencilState,
    cull: Option<wgpu::Face>,
}

impl Recipe {
    fn build(&self, device: &wgpu::Device, scale: f32) -> (Pipeline, Pipeline) {
        let desc = Descriptor {
            label: &self.label,
            vertex: &self.vertex,
            fragment: &self.fragment,
            buffers: &self.buffers,
            targets: &self.targets,
            depth: Some(self.depth.clone()),
            cull: self.cull,
        };
        (self.ordinary.clone(), build(device, &self.layout, &self.module, self.samples, desc, scale))
    }
}

#[derive(Default)]
pub(super) struct RecipesBuilder(Mutex<Vec<Recipe>>);

impl RecipesBuilder {
    /// Make the regular pipeline. Only depth biases pushing geometry back scale with the raster.
    pub fn create(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        samples: u32,
        desc: Descriptor<'_>,
    ) -> Pipeline {
        let depth = desc.depth.clone().filter(|d| {
            let slope = d.bias.slope_scale;
            slope != 0.0 && (slope < 0.0) == super::reversed_depth(Some(d.format))
        });
        let ordinary = build(device, layout, module, samples, Descriptor { depth: desc.depth.clone(), ..desc }, 1.0);
        if let Some(depth) = depth {
            let mut recipes = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // A pipeline job that the driver refuses on its worker runs again on the renderer's
            // thread. Retain the recipe of the pipeline returned from that second attempt.
            recipes.retain(|r| r.label != desc.label || r.vertex != desc.vertex || r.fragment != desc.fragment || r.layout != *layout);
            recipes.push(Recipe {
                ordinary: ordinary.clone(),
                layout: layout.clone(),
                module: module.clone(),
                samples,
                label: desc.label.to_owned(),
                vertex: desc.vertex.to_owned(),
                fragment: desc.fragment.to_owned(),
                buffers: desc.buffers.to_vec(),
                targets: desc.targets.to_vec(),
                depth,
                cull: desc.cull,
            });
        }
        ordinary
    }

    pub fn finish(&self) -> Variants {
        Variants { recipes: std::mem::take(&mut *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)), cached: VecDeque::new() }
    }

    pub fn extend(&self, other: Self) {
        let recipes = other.0.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend(recipes);
    }
}

pub(super) struct Variants {
    recipes: Vec<Recipe>,
    /// Keep a few recent scales for tiled views drawing at different resolutions.
    cached: VecDeque<(f32, Option<Pipelines>)>,
}

impl Variants {
    /// Round down slightly so dimensions rounded to whole pixels do not rebuild pipelines
    /// during resize or give the hardware slope more reach than one output pixel.
    pub fn prepare(&mut self, device: &wgpu::Device, output: [f32; 2], raster: Option<[u32; 2]>) -> f32 {
        let scale = raster.map_or(1.0, |[w, h]| (w as f32 / output[0].max(1.0)).min(h as f32 / output[1].max(1.0)));
        let scale = ((scale * 16.0).floor() / 16.0).max(1.0);
        if scale == 1.0 || self.recipes.is_empty() {
            return 1.0;
        }
        let cached = self.cached.iter().position(|(key, _)| *key == scale).and_then(|i| self.cached.remove(i));
        let cached = cached.unwrap_or_else(|| {
            let pipes = super::allocated(device, || self.recipes.iter().map(|r| r.build(device, scale)).collect());
            (scale, pipes.map_err(|e| log::warn!("the GPU refused pipelines for a {scale}× depth slope: {e}")).ok())
        });
        let applied = if cached.1.is_some() { scale } else { 1.0 };
        self.cached.push_front(cached);
        self.cached.truncate(CACHED_SCALES);
        applied
    }

    pub fn at(&self, scale: f32) -> Selection<'_> {
        Selection(self.cached.iter().find(|(key, _)| *key == scale).and_then(|(_, pipes)| pipes.as_ref()))
    }
}

pub(super) struct Selection<'a>(Option<&'a Pipelines>);

impl Selection<'_> {
    pub fn get<'a>(&'a self, ordinary: &'a Pipeline) -> &'a Pipeline {
        self.0.and_then(|pipes| pipes.get(ordinary)).unwrap_or(ordinary)
    }
}
