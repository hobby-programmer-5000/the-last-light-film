import bpy, time, math, sys
t0=time.time()
import addon_utils
addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
hi = HumanService._create_default_human_info_dict()
hi["phenotype"]["gender"]=1.0; hi["phenotype"]["muscle"]=0.75; hi["phenotype"]["height"]=0.7
hi["rig"]="default"
ds = HumanService.get_default_deserialization_settings()
ds["load_clothes"]=False; ds["subdiv_levels"]=0
bm = HumanService.deserialize_from_dict(hi, ds)
print("BASEMESH", bm.name, len(bm.data.vertices), bm.dimensions[:], "parent", bm.parent and bm.parent.name, "t", time.time()-t0)
print("OBJS", [(o.name,o.type) for o in bpy.data.objects])
arm = bm.parent
if arm:
    print("BONES", len(arm.data.bones), [b.name for b in arm.data.bones][:40])
print("SHAPEKEYS", bm.data.shape_keys and len(bm.data.shape_keys.key_blocks))
print("MODS", [(m.name,m.type) for m in bm.modifiers])
print("VG", len(bm.vertex_groups), [g.name for g in bm.vertex_groups][:15])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
