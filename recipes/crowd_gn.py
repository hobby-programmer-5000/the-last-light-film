import os, bpy, math, sys, time, bmesh
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "film"))
import core as C
sc=C.reset_scene(); col=C.collection("army")
# unit mesh
bm=bmesh.new(); C.bm_box(bm,(0,0,0.9),(0.5,0.3,1.2)); C.bm_sphere(bm,(0,0,1.7),0.18); C.bm_cyl(bm,(0.3,0,1.6),0.02,2.4)
unit=C.bmesh_object("unit",bm,col,C.material("u","#555a66",rough=0.4,metal=0.6)); unit.hide_render=True; unit.hide_viewport=True
src=C.mesh_object("army_src",[(0,0,0)],[],col)  # GN replaces geometry
tree,gi,go=C.gn_tree("ArmyGN",[("Speed","NodeSocketFloat"),("Unit","NodeSocketObject")])
N=tree.nodes; L=tree.links.new
grid=N.new("GeometryNodeMeshGrid"); grid.inputs["Size X"].default_value=200; grid.inputs["Size Y"].default_value=60
grid.inputs["Vertices X"].default_value=150; grid.inputs["Vertices Y"].default_value=45
m2p=N.new("GeometryNodeMeshToPoints"); L(grid.outputs[0],m2p.inputs[0])
t=N.new("GeometryNodeInputSceneTime")
idx=N.new("GeometryNodeInputIndex")
rnd=N.new("FunctionNodeRandomValue"); rnd.data_type='FLOAT'; L(idx.outputs[0],rnd.inputs["ID"])
# jitter xy
rv=N.new("FunctionNodeRandomValue"); rv.data_type='FLOAT_VECTOR'; rv.inputs["Min"].default_value=(-0.5,-0.5,0); rv.inputs["Max"].default_value=(0.5,0.5,0)
# forward motion: y += time*speed ; bob z = abs(sin(time*8+phase))*0.08
mul=N.new("ShaderNodeMath"); mul.operation='MULTIPLY'; L(t.outputs["Seconds"],mul.inputs[0]); L(gi.outputs["Speed"],mul.inputs[1])
ph=N.new("ShaderNodeMath"); ph.operation='MULTIPLY_ADD'; L(t.outputs["Seconds"],ph.inputs[0]); ph.inputs[1].default_value=8.0; L(rnd.outputs["Value"],ph.inputs[2])
sn=N.new("ShaderNodeMath"); sn.operation='SINE'; L(ph.outputs[0],sn.inputs[0])
ab=N.new("ShaderNodeMath"); ab.operation='ABSOLUTE'; L(sn.outputs[0],ab.inputs[0])
bz=N.new("ShaderNodeMath"); bz.operation='MULTIPLY'; L(ab.outputs[0],bz.inputs[0]); bz.inputs[1].default_value=0.12
cmb=N.new("ShaderNodeCombineXYZ"); L(mul.outputs[0],cmb.inputs["Y"]); L(bz.outputs[0],cmb.inputs["Z"])
add=N.new("ShaderNodeVectorMath"); add.operation='ADD'; L(cmb.outputs[0],add.inputs[0]); L(rv.outputs["Value"],add.inputs[1])
sp=N.new("GeometryNodeSetPosition"); L(m2p.outputs[0],sp.inputs["Geometry"]); L(add.outputs[0],sp.inputs["Offset"])
oi=N.new("GeometryNodeObjectInfo"); oi.transform_space='ORIGINAL'; L(gi.outputs["Unit"],oi.inputs["Object"])
iop=N.new("GeometryNodeInstanceOnPoints"); L(sp.outputs[0],iop.inputs["Points"]); L(oi.outputs["Geometry"],iop.inputs["Instance"])
L(iop.outputs[0],go.inputs[0])
mod=C.gn_modifier(src,tree,Speed=1.4,Unit=unit)
bpy.ops.object.light_add(type='SUN',rotation=(math.radians(55),0,math.radians(30)))
bpy.ops.mesh.primitive_plane_add(size=600)
cam=bpy.data.objects.new("cam",bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); cam.location=(0,-120,40); cam.rotation_euler=C.look_at_euler(cam.location,(0,0,0)); sc.camera=cam
sc.render.engine='BLENDER_EEVEE'; sc.render.resolution_x=960; sc.render.resolution_y=540
for f in (1,49):
    sc.frame_set(f)
    dg=bpy.context.evaluated_depsgraph_get(); ev=src.evaluated_get(dg)
    n=sum(1 for i in dg.object_instances if i.is_instance and i.parent and i.parent.name=="army_src")
    print("FRAME", f, "instances", n)
sc.render.filepath=sys.argv[-1]; t0=time.time(); bpy.ops.render.render(write_still=True); print("T", time.time()-t0)
