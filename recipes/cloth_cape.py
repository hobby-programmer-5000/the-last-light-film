import os, bpy, math, time, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "film"))
import core as C
sc=C.reset_scene(); col=C.collection("c")
bpy.ops.mesh.primitive_grid_add(x_subdivisions=30,y_subdivisions=40,size=1,location=(0,0,3)); cape=bpy.context.object
cape.scale=(1.2,2.0,1); cape.rotation_euler=(math.radians(90),0,0); bpy.ops.object.transform_apply(scale=True,rotation=True)
vg=cape.vertex_groups.new(name="pin"); top=[v.index for v in cape.data.vertices if v.co.z>3.95]; vg.add(top,1.0,'REPLACE')
cl=cape.modifiers.new("Cloth",'CLOTH'); cl.settings.vertex_group_mass="pin"; cl.settings.quality=5
cl.point_cache.frame_start=1; cl.point_cache.frame_end=120
bpy.ops.object.effector_add(type='WIND',location=(0,-5,3),rotation=(math.radians(-90),0,0)); w=bpy.context.object; w.field.strength=400; w.field.noise=2
sc.frame_start=1; sc.frame_end=120
t=time.time()
with bpy.context.temp_override(scene=sc, active_object=cape, point_cache=cl.point_cache):
    bpy.ops.ptcache.bake(bake=True)
print("BAKE", time.time()-t, cl.point_cache.is_baked)
sc.frame_set(100); dg=bpy.context.evaluated_depsgraph_get(); ev=cape.evaluated_get(dg)
zs=[v.co.z for v in ev.data.vertices]; ys=[v.co.y for v in ev.data.vertices]
print("F100 zmin", min(zs), "ymin", min(ys), "ymax", max(ys))
