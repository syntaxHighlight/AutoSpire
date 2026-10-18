	.method public hidebysig specialname rtspecialname
		instance void .ctor () cil managed
	{
		// Method begins at RVA 0x4dc60
		// Header size: 1
		// Code size: 14 (0xe)
		.maxstack 8

		IL_0000: ldarg.0
		IL_0001: ldc.i4.1
		IL_0002: stfld bool MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::'<CanBeModified>k__BackingField'
		IL_0007: ldarg.0
		IL_0008: call instance void [System.Runtime]System.Object::.ctor()
		IL_000d: ret
	} // end of method SerializableMapPoint::.ctor

	// Properties
	.property instance valuetype MegaCrit.Sts2.Core.Map.MapCoord Coord()
	{
		.custom instance void [System.Text.Json]System.Text.Json.Serialization.JsonPropertyNameAttribute::.ctor(string) = (
			01 00 05 63 6f 6f 72 64 00 00
		)
		.get instance valuetype MegaCrit.Sts2.Core.Map.MapCoord MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::get_Coord()
		.set instance void MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::set_Coord(valuetype MegaCrit.Sts2.Core.Map.MapCoord)
	}
	.property instance valuetype MegaCrit.Sts2.Core.Map.MapPointType PointType()
	{
		.custom instance void [System.Text.Json]System.Text.Json.Serialization.JsonPropertyNameAttribute::.ctor(string) = (
			01 00 04 74 79 70 65 00 00
		)
		.get instance valuetype MegaCrit.Sts2.Core.Map.MapPointType MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::get_PointType()
		.set instance void MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::set_PointType(valuetype MegaCrit.Sts2.Core.Map.MapPointType)
	}
	.property instance bool CanBeModified()
	{
		.custom instance void [System.Text.Json]System.Text.Json.Serialization.JsonPropertyNameAttribute::.ctor(string) = (
			01 00 0a 63 61 6e 5f 6d 6f 64 69 66 79 00 00
		)
		.custom instance void [System.Text.Json]System.Text.Json.Serialization.JsonIgnoreAttribute::.ctor() = (
			01 00 01 00 54 55 80 87 53 79 73 74 65 6d 2e 54
			65 78 74 2e 4a 73 6f 6e 2e 53 65 72 69 61 6c 69
			7a 61 74 69 6f 6e 2e 4a 73 6f 6e 49 67 6e 6f 72
			65 43 6f 6e 64 69 74 69 6f 6e 2c 20 53 79 73 74
			65 6d 2e 54 65 78 74 2e 4a 73 6f 6e 2c 20 56 65
			72 73 69 6f 6e 3d 39 2e 30 2e 30 2e 30 2c 20 43
			75 6c 74 75 72 65 3d 6e 65 75 74 72 61 6c 2c 20
			50 75 62 6c 69 63 4b 65 79 54 6f 6b 65 6e 3d 63
			63 37 62 31 33 66 66 63 64 32 64 64 64 35 31 09
			43 6f 6e 64 69 74 69 6f 6e 02 00 00 00
		)
		.get instance bool MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::get_CanBeModified()
		.set instance void MegaCrit.Sts2.Core.Saves.Runs.SerializableMapPoint::set_CanBeModified(bool)
	}
